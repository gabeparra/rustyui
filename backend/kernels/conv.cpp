// cuDNN convolution forward as PyTorch 2.11 runs it without benchmarking
// (aten/src/ATen/native/cudnn/Conv_v8.cpp: build_opgraph, get_configs_from_heuristics, try_configs,
// run_conv_plan): one ConvolutionForward operation on tensors 'x', 'w', 'y' with their own
// alignments, a FLOAT compute type for half and bfloat16, the engine configs cuDNN's instant
// heuristics give (those that down-convert inputs left out), tried in order until one builds and
// runs, then its fallback list. ComfyUI leaves benchmarking off, so the plan torch settles on is
// the first of those that works, and the same graph on the same cuDNN settles on the same one.

#include <cudnn_frontend.h>
#include <cudnn_frontend_find_plan.h>
#include <cudnn_frontend_get_plan.h>

#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

// getAlignment: the largest power of two up to 32 that divides the address
uint8_t alignment_of(const void *p) {
    uintptr_t address = reinterpret_cast<uintptr_t>(p);
    uint8_t alignment = 1;
    for (; alignment < 32; alignment *= 2) {
        if (address % (alignment * 2)) return alignment;
    }
    return alignment;
}

// fixSizeOneDimStride (aten/src/ATen/cudnn/Descriptors.h): size-one dims get the stride their
// place in the memory order gives them, contiguous order (W, H, [D,] C, N) or channels-last
// (C, W, H, [D,] N)
std::vector<int64_t> fixed_strides(int dim, const int64_t *size, const int64_t *stride, bool nhwc) {
    std::vector<int64_t> s(stride, stride + dim);
    int64_t z = 1;
    std::vector<int> permutation;
    if (nhwc) permutation.push_back(1);
    for (int d = dim - 1; d > 1; d--) permutation.push_back(d);
    if (!nhwc) permutation.push_back(1);
    permutation.push_back(0);
    for (int d : permutation) {
        if (size[d] == 1) {
            s[d] = z;
        } else {
            z *= size[d];
        }
    }
    return s;
}

cudnn_frontend::Tensor tensor_desc(int nd, const int64_t *dims, const int64_t *strides, int64_t id, uint8_t alignment,
                                   cudnnDataType_t dt, bool nhwc) {
    auto s = fixed_strides(nd, dims, strides, nhwc);
    return cudnn_frontend::TensorBuilder()
        .setDim(nd, dims)
        .setStrides(nd, s.data())
        .setId(id)
        .setAlignment(alignment)
        .setDataType(dt)
        .setVirtual(false)
        .build();
}

// filterEngineConfigs for a non-deterministic run: engines that down-convert their inputs are left
// out (and, for float inputs, tensor-core engines only when TF32 is off, which ComfyUI never sets)
void filter_configs(cudnn_frontend::EngineConfigList &from, cudnn_frontend::EngineConfigList &to) {
    auto drop = [](cudnnBackendDescriptor_t c) {
        return cudnn_frontend::hasNumericalNote<CUDNN_NUMERICAL_NOTE_DOWN_CONVERT_INPUTS>(c);
    };
    cudnn_frontend::filter(from, to, drop);
}

// one cuDNN handle and plan cache per thread (torch keeps them per thread too)
struct State {
    cudnnHandle_t handle = nullptr;
    std::unordered_map<std::string, cudnn_frontend::ExecutionPlan> plans;

    ~State() {
        // A new render thread is started after every offload or /free.
        // Release the descriptors before the handle they were built with.
        plans.clear();
        if (handle) cudnnDestroy(handle);
    }
};

State &state() {
    thread_local State s;
    return s;
}

// run_conv_plan: the data pointers by uid, the plan's workspace taken from the stream's pool for
// this call and given back after it (stream-ordered, as torch's caching allocator lends it), so no
// convolution keeps a large workspace for the rest of the process. `oom` says the card had no room
// for the workspace.
cudnnStatus_t run_plan(State &st, cudaStream_t stream, cudnn_frontend::ExecutionPlan &plan, void *x, void *y, void *w, bool &oom) {
    oom = false;
    int64_t need = plan.getWorkspaceSize();
    void *ws = nullptr;
    if (need > 0 && cudaMallocAsync(&ws, need, stream) != cudaSuccess) {
        cudaGetLastError();
        oom = true;
        return CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED;
    }
    void *ptrs[3] = {x, y, w};
    int64_t uids[3] = {'x', 'y', 'w'};
    auto pack = cudnn_frontend::VariantPackBuilder()
                    .setWorkspacePointer(ws)
                    .setDataPointers(3, ptrs)
                    .setUids(3, uids)
                    .build();
    cudnnStatus_t s = cudnnBackendExecute(st.handle, plan.get_raw_desc(), pack.get_raw_desc());
    if (ws) cudaFreeAsync(ws, stream);
    return s;
}

// Plan tags are implementation details. Other releases and devices use
// the same heuristics as before, even when tuning has been requested.
bool qualified_device() {
    if (cudnnGetVersion() != 91900) return false;
    int gpu;
    cudaDeviceProp device{};
    if (cudaGetDevice(&gpu) != cudaSuccess || cudaGetDeviceProperties(&device, gpu) != cudaSuccess) return false;
    if (std::strcmp(device.name, "NVIDIA GeForce RTX 4090") && std::strcmp(device.name, "NVIDIA GeForce RTX 4070 Ti SUPER")) {
        return false;
    }
    return true;
}

// Engine 23 varies k12 with the input layout. Keep the split and tile
// parameters from the NCHW plan, replacing only that numeric value.
constexpr std::string_view engine23_tail(std::string_view tag) {
    constexpr std::string_view prefix = "ConvFwd_eng23_k2=0_k12=";
    constexpr std::string_view split = "_k13=1_k14=2_k15=0_k17=";
    if (tag.substr(0, prefix.size()) != prefix) return {};
    tag.remove_prefix(prefix.size());
    if (!tag.empty() && tag.front() == '-') tag.remove_prefix(1);
    const auto end = tag.find_first_not_of("0123456789");
    if (end == 0 || end == tag.npos || tag.substr(end, split.size()) != split) return {};
    return tag.substr(end);
}
static_assert(engine23_tail("ConvFwd_eng23_k2=0_k12=1_k13=1_k14=2_k15=0_k17=480_k18=0_k23=0") ==
              "_k13=1_k14=2_k15=0_k17=480_k18=0_k23=0");
static_assert(engine23_tail("ConvFwd_eng23_k2=0_k12=-1_k13=1_k14=20_k15=0_k17=480").empty());

// Look up only candidates known to use a compatible accumulation order.
// The first forward compares the raw half bits for this layer and size.
std::string unet_plan(const std::string &tag, bool up) {
    if (up && tag == "ConvFwd_eng51_k2=3_k13=1_k14=1_k18=0_k23=0")
        return "ConvFwd_eng51_k2=3_k13=1_k14=1_k18=0_k23=2";
    auto is = [&](const char *part) {
        const size_t pos = tag.find(part);
        if (pos == std::string::npos) return false;
        const size_t end = pos + std::strlen(part);
        return end == tag.size() || tag[end] == '_';
    };
    if (is("eng22_k2=0_k13=1_k14=2") || is("eng45_k2=1_k5=4_k14=2") || is("eng51_k2=3_k13=1_k14=1")) return "ConvFwd_eng45_k2=1_k5=4_k14=2";
    if (is("eng45_k2=5_k5=4_k14=4")) return "ConvFwd_eng45_k2=5_k5=4_k14=4";
    if (is("eng45_k2=0_k5=3_k14=2") || is("eng51_k2=4_k13=0_k14=3") || is("eng51_k2=0_k13=0_k14=2")) return "ConvFwd_eng51_k2=1_k13=0_k14=3_k18=0_k23=2";
    const auto tail = engine23_tail(tag);
    if (!tail.empty()) return "ConvFwd_eng23_k2=0_k12=-1" + std::string(tail);
    return "";
}

// Restrict engine 34 to the exact full and edge descriptors we measured.
// A square corner or any different tile grid keeps the default plan.
constexpr int64_t esrgan_workspace(int64_t h, int64_t w) {
    if (h == 512 && w == 512) return 1572992;
    if ((h == 64 && w == 512) || (h == 512 && w == 64)) return 196736;
    if ((h == 96 && w == 512) || (h == 512 && w == 96)) return 295040;
    return 0;
}
static_assert(esrgan_workspace(96, 96) == 0 && esrgan_workspace(512, 128) == 0);

// The fourth 3x3 convolution in the ESRGAN dense block is unusually
// slow with the instant heuristic on these two Ada cards. Restrict the
// alternative to the tested release, device, reference tag and workspace.
// All other descriptors keep cuDNN's regular order of preference.
bool try_esrgan_plan(State &st, cudaStream_t stream, cudnn_frontend::OperationGraph &graph,
                     const std::string &key, void *x, void *y, void *w, int64_t workspace) {
    if (!workspace || !qualified_device()) return false;
    for (auto mode : {CUDNN_HEUR_MODE_INSTANT, CUDNN_HEUR_MODE_B, CUDNN_HEUR_MODE_FALLBACK}) {
        try {
            auto h = cudnn_frontend::EngineHeuristicsBuilder().setOperationGraph(graph).setHeurMode(mode).build();
            cudnn_frontend::EngineConfigList candidates;
            filter_configs(h.getEngineConfig(h.getEngineConfigCount()), candidates);
            for (auto &config : candidates) {
                try {
                    auto plan = cudnn_frontend::ExecutionPlanBuilder().setHandle(st.handle).setEngineConfig(config, graph.getTag()).build();
                    if (plan.getTag() != "ConvFwd_eng34_k2=2_k4=1_k5=0_k6=0_k7=0_k19=0" || plan.getWorkspaceSize() != workspace) continue;
                    bool oom = false;
                    if (run_plan(st, stream, plan, x, y, w, oom) != CUDNN_STATUS_SUCCESS) return false;
                    std::fprintf(stderr, "[engine] selected tuned ESRGAN convolution (%s)\n", plan.getTag().c_str());
                    st.plans.emplace(key, std::move(plan));
                    return true;
                } catch (cudnn_frontend::cudnnException &) {
                    // An unsupported configuration does not rule out later ones.
                }
            }
        } catch (cudnn_frontend::cudnnException &) {
            // Some heuristic lists are unavailable for a given convolution.
        }
    }
    return false;
}

}  // namespace

extern "C" {
int rustyui_tuned_device() { return qualified_device() ? 1 : 0; }


// op 0: y = conv(x, w); op 1: x = the backward-data convolution of y (a transposed convolution, as
// torch's cudnn_convolution_transpose runs it), for nd-dimensional (4: NCHW, 5: NCDHW) tensors in
// torch's layout description (sizes and strides in elements), padding, stride and dilation per
// spatial dimension, dtype 0 bfloat16, 1 half, 2 float, nhwc 1 when torch runs the convolution
// channels-last (its input or weight is). Op 2 is forward with the optional
// ESRGAN plan and a separate cache key. Groups follow from x's and w's channels.
// Ops 3 and 4 request the UNet residual and upsample plans. Return 1
// if no corresponding plan is available, 0 on success, -1 on error.
int rustyui_conv(void *stream_, int op_kind, int dtype, int nhwc, int nd, const int64_t *x_dim, const int64_t *x_stride, const int64_t *w_dim,
                 const int64_t *w_stride, const int64_t *y_dim, const int64_t *y_stride, const int64_t *pad,
                 const int64_t *stride, const int64_t *dil, void *x, void *w, void *y, char *err, int err_len) {
    const cudnnBackendDescriptorType_t kind = op_kind == 1 ? CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR
                                                           : CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_);
    State &st = state();
    if (!st.handle) {
        cudnnStatus_t s = cudnnCreate(&st.handle);
        if (s != CUDNN_STATUS_SUCCESS) {
            snprintf(err, err_len, "cudnnCreate: %s", cudnnGetErrorString(s));
            st.handle = nullptr;
            return -1;
        }
    }
    cudnnStatus_t s = cudnnSetStream(st.handle, stream);
    if (s != CUDNN_STATUS_SUCCESS) {
        snprintf(err, err_len, "cudnnSetStream: %s", cudnnGetErrorString(s));
        return -1;
    }
    cudnnDataType_t dt = dtype == 0 ? CUDNN_DATA_BFLOAT16 : dtype == 1 ? CUDNN_DATA_HALF : CUDNN_DATA_FLOAT;
    int ns = nd - 2;
    uint8_t ax = alignment_of(x), aw = alignment_of(w), ay = alignment_of(y);

    // the cache key: what torch's CacheKey holds for a forward convolution
    auto key_for = [&](int op, int last, const int64_t *xs, const int64_t *ws, const int64_t *ys) {
        std::string key = std::to_string(op) + ":" + std::to_string(dtype) + ":" + std::to_string(last) + ":" + std::to_string(nd);
        for (const int64_t *a : {x_dim, xs, w_dim, ws, y_dim, ys}) {
            for (int i = 0; i < nd; i++) key += "," + std::to_string(a[i]);
        }
        for (const int64_t *a : {pad, stride, dil}) {
            for (int i = 0; i < ns; i++) key += ";" + std::to_string(a[i]);
        }
        key += "|" + std::to_string(ax) + "," + std::to_string(aw) + "," + std::to_string(ay);
        return key;
    };
    std::string key = key_for(op_kind, nhwc, x_stride, w_stride, y_stride);

    // no room for a workspace is an out-of-memory error the caller can free memory for and retry;
    // moving on to an engine that needs less (torch's try_configs does) would change the plan, and
    // with it the result, for the rest of the process
    bool oom = false;
    auto out_of_memory = [&](cudnn_frontend::ExecutionPlan &plan) {
        snprintf(err, err_len, "out of memory: no room on the card for cuDNN's %lld-byte workspace", (long long)plan.getWorkspaceSize());
        return -1;
    };
    auto found = st.plans.find(key);
    if (found != st.plans.end()) {
        s = run_plan(st, stream, found->second, x, y, w, oom);
        if (s == CUDNN_STATUS_SUCCESS) return 0;
        if (oom) return out_of_memory(found->second);
        snprintf(err, err_len, "cuDNN convolution: %s", cudnnGetErrorString(s));
        return -1;
    }

    const bool unet = op_kind == 3 || op_kind == 4;
    std::string requested;
    if (unet) {
        if (nd != 4 || !nhwc || dtype != 1 || ax != 32 || aw != 32 || ay != 32 || !qualified_device()) return 1;
        // Match the plan that actually ran on NCHW data. Missing reference
        // plans or unfamiliar tags simply disable the shortcut.
        auto nchw = [](const int64_t *d) {
            return std::array<int64_t, 4>{d[1] * d[2] * d[3], d[2] * d[3], d[3], 1};
        };
        auto ref = st.plans.find(key_for(0, 0, nchw(x_dim).data(), nchw(w_dim).data(), nchw(y_dim).data()));
        if (ref == st.plans.end()) return 1;
        requested = unet_plan(ref->second.getTag(), op_kind == 4);
        if (requested.empty()) return 1;
    }
    try {
        // build_opgraph
        auto conv = cudnn_frontend::ConvDescBuilder()
                        .setDataType(CUDNN_DATA_FLOAT)
                        .setMathMode(CUDNN_CROSS_CORRELATION)
                        .setNDims(ns)
                        .setStrides(ns, stride)
                        .setPrePadding(ns, pad)
                        .setPostPadding(ns, pad)
                        .setDilation(ns, dil)
                        .build();
        auto op = cudnn_frontend::OperationBuilder(kind)
                      .setxDesc(tensor_desc(nd, x_dim, x_stride, 'x', ax, dt, nhwc != 0))
                      .setyDesc(tensor_desc(nd, y_dim, y_stride, 'y', ay, dt, nhwc != 0))
                      .setwDesc(tensor_desc(nd, w_dim, w_stride, 'w', aw, dt, nhwc != 0))
                      .setcDesc(conv)
                      .build();
        std::array<cudnn_frontend::Operation const *, 1> ops = {&op};
        auto graph = cudnn_frontend::OperationGraphBuilder().setHandle(st.handle).setOperationGraph(ops.size(), ops.data()).build();
        std::string tag = graph.getTag();

        // get_configs_from_heuristics: instant-mode heuristics first, then the fallback list
        auto heuristics_source = [](cudnn_frontend::OperationGraph &g) -> cudnn_frontend::EngineConfigList {
            auto h = cudnn_frontend::EngineHeuristicsBuilder().setOperationGraph(g).setHeurMode(CUDNN_HEUR_MODE_INSTANT).build();
            auto &configs = h.getEngineConfig(h.getEngineConfigCount());
            cudnn_frontend::EngineConfigList kept;
            filter_configs(configs, kept);
            return kept;
        };
        auto fallback_source = [kind](cudnn_frontend::OperationGraph &g) -> cudnn_frontend::EngineConfigList {
            auto f = cudnn_frontend::EngineFallbackListBuilder()
                         .setOperationGraph(g)
                         .setOperation(kind)
                         .build();
            auto &list = f.getFallbackList();
            cudnn_frontend::EngineConfigList kept;
            filter_configs(list, kept);
            return kept;
        };
        for (int pass = 0; pass < (unet ? 1 : 2); pass++) {
            std::vector<cudnn_frontend::GeneratorSource> sources;
            if (pass == 0) {
                sources.push_back(heuristics_source);
            } else {
                sources.push_back(fallback_source);
            }
            cudnn_frontend::EngineConfigGenerator generator(sources.size(), sources.data());
            auto configs = generator.generate_engine_config(graph);
            // try_configs: the first that builds and runs is the plan
            for (auto &config : configs) {
                try {
                    auto plan = cudnn_frontend::ExecutionPlanBuilder().setHandle(st.handle).setEngineConfig(config, tag).build();
                    if (unet && plan.getTag() != requested) continue;
                    if (op_kind == 2) {
                        // A plan cached for this key must always be the candidate.
                        // Otherwise a later alignment could skip the bit check.
                        if (pass != 0 || dtype != 2 || nhwc || nd != 4 || ax != 32 || aw != 32 || ay != 32 ||
                            x_dim[0] != 1 || x_dim[1] != 160 ||
                            w_dim[0] != 32 || w_dim[1] != 160 || w_dim[2] != 3 || w_dim[3] != 3 ||
                            pad[0] != 1 || pad[1] != 1 || stride[0] != 1 || stride[1] != 1 || dil[0] != 1 || dil[1] != 1 ||
                            plan.getTag() != "ConvFwd_eng28_k2=3_k3=0") return 1;
                        return try_esrgan_plan(st, stream, graph, key, x, y, w, esrgan_workspace(x_dim[2], x_dim[3])) ? 0 : 1;
                    }
                    if (run_plan(st, stream, plan, x, y, w, oom) != CUDNN_STATUS_SUCCESS) {
                        if (unet) return 1;
                        if (oom) return out_of_memory(plan);
                        continue;
                    }
                    st.plans.emplace(key, std::move(plan));
                    return 0;
                } catch (cudnn_frontend::cudnnException &) {
                }
            }
        }
        if (unet || op_kind == 2) return 1;
        snprintf(err, err_len, "cuDNN found no engine for this convolution");
        return -1;
    } catch (cudnn_frontend::cudnnException &e) {
        if (unet || op_kind == 2) return 1;
        snprintf(err, err_len, "cudnn_frontend: %s", e.what());
        return -1;
    }
}

// The engine a cached plan runs (its tag), for checking which one was chosen; empty if none yet
int rustyui_conv_plans(char *out, int out_len) {
    std::string all;
    for (auto &[key, plan] : state().plans) all += plan.getTag() + "\n";
    snprintf(out, out_len, "%s", all.c_str());
    return static_cast<int>(state().plans.size());
}

}  // extern "C"
