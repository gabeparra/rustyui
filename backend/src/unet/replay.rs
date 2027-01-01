//! CUDA Graph replay for the fixed-shape part of a plain SDXL denoiser.
//! The sampler still owns all scheduling, random draws and guidance.
use super::{Unet, KV};
use anyhow::{ensure, Context, Result};
use candle_core::cuda_backend::cudarc::driver::{sys, CudaGraph, CudaStream};
use candle_core::{DType, Device, Tensor, TensorId};
use std::cell::{Cell, RefCell};
use std::sync::Arc;
use std::time::Instant;

/// The cache lives inside its specific UNet. Dropping or parking that UNet
/// invalidates the captured weight pointers before any weights go away.
#[derive(Default)]
pub(super) struct Cache {
    entries: RefCell<Vec<Replay>>,
    disabled: Cell<bool>,
}

// Graph allocations have a CUDA pool separate from the normal stream
// allocator. A regular stream synchronize alone leaves this pool resident.
fn trim(stream: &CudaStream) {
    let device = stream.context().cu_device();
    if let Err(e) = unsafe { sys::cuDeviceGraphMemTrim(device) }.result() {
        eprintln!("[graph] could not trim graph memory: {e:?}");
    }
}

impl Drop for Cache {
    fn drop(&mut self) {
        let entries = self.entries.get_mut();
        if let Some(first) = entries.first() {
            let stream = first.stream.clone();
            entries.clear();
            if stream.synchronize().is_ok() {
                trim(&stream);
            }
        }
    }
}

// Identity of the immutable contexts *before* building the CFG batch.
// Repeating a prompt can create a new concatenation of the same pair.
type ContextKey = (TensorId, Option<TensorId>);

struct Replay {
    stream: Arc<CudaStream>,
    graph: CudaGraph,
    x: Tensor,
    emb: Tensor,
    output: Tensor,
    /// None while the prompt's keys and values are being replaced
    context: Option<ContextKey>,
    ctx_shape: Vec<usize>,
    // The only prompt inputs to forward_embedded are the preprojected
    // cross-attention keys and values. Their addresses must remain stable.
    kv: Vec<(TensorId, Tensor)>,
}

fn eligible(shape: (usize, usize, usize, usize), dtype: DType) -> bool {
    let (batch, channels, h, w) = shape;
    // Odd downsample sizes take nearest_to's CPU-generated index tensors.
    // A graph must never capture a transfer from a temporary host buffer.
    matches!(batch, 1 | 2) && channels == 4 && h != 0 && w != 0 && h.is_multiple_of(4) && w.is_multiple_of(4) && dtype == DType::F16
}

/// A library fallback can stage metadata or a scalar through a temporary
/// host slice. CUDA would record the pointer, not retain the slice. Check
/// the finished graph once before its first launch.
fn validate_nodes(graph: &CudaGraph) -> Result<()> {
    use sys::CUgraphNodeType::*;
    use sys::CUmemorytype::CU_MEMORYTYPE_DEVICE;

    let mut count = 0;
    // The graph owns the node handles and is never modified after capture.
    unsafe { sys::cuGraphGetNodes(graph.cu_graph(), std::ptr::null_mut(), &mut count) }.result()?;
    ensure!(count > 0, "empty capture");
    let mut nodes = vec![std::ptr::null_mut(); count];
    unsafe { sys::cuGraphGetNodes(graph.cu_graph(), nodes.as_mut_ptr(), &mut count) }.result()?;
    for node in nodes {
        let mut kind = CU_GRAPH_NODE_TYPE_EMPTY;
        unsafe { sys::cuGraphNodeGetType(node, &mut kind) }.result()?;
        match kind {
            CU_GRAPH_NODE_TYPE_KERNEL
            | CU_GRAPH_NODE_TYPE_MEMSET
            | CU_GRAPH_NODE_TYPE_EMPTY
            | CU_GRAPH_NODE_TYPE_MEM_ALLOC
            | CU_GRAPH_NODE_TYPE_MEM_FREE => {}
            CU_GRAPH_NODE_TYPE_MEMCPY => {
                // Leave unused pointer fields null. On success CUDA fills
                // both memory type fields and the active copy parameters.
                let mut params = std::mem::MaybeUninit::zeroed();
                let copy = unsafe {
                    sys::cuGraphMemcpyNodeGetParams(node, params.as_mut_ptr()).result()?;
                    params.assume_init()
                };
                ensure!(
                    copy.srcMemoryType == CU_MEMORYTYPE_DEVICE && copy.dstMemoryType == CU_MEMORYTYPE_DEVICE,
                    "captured a non-device transfer"
                );
            }
            other => anyhow::bail!("unsupported graph node {other:?}"),
        }
    }
    Ok(())
}

fn record(stream: &Arc<CudaStream>, forward: impl FnOnce() -> Result<()>) -> Result<CudaGraph> {
    stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    let result = forward();
    // Even failed captures must be ended on the same stream.
    let end = stream.end_capture(sys::CUgraphInstantiate_flags(0));
    result?;
    let graph = end?.context("capture returned an empty graph")?;
    validate_nodes(&graph)?;
    Ok(graph)
}

/// Materialize long-lived prompt projections before allocating the first
/// spatial activations. The usual attention path reads the same tensors from
/// the sampler's cache. This keeps graph inputs out of temporary storage
/// pages that the decoder and upscaler will need after sampling.
fn prepare_context<'a>(ctx: &Tensor, layers: impl Iterator<Item = &'a super::Linear>) -> Result<()> {
    if !KV.with(|c| c.borrow().is_some()) {
        return Ok(());
    }
    for layer in layers {
        super::project_ctx(layer, ctx)?;
    }
    Ok(())
}

impl Replay {
    fn capture(unet: &Unet, x: &Tensor, emb: &Tensor, ctx: &Tensor, key: ContextKey, stream: &Arc<CudaStream>) -> Result<Self> {
        let kv = KV.with(|cell| {
            let cache = cell.borrow();
            cache
                .as_ref()
                .into_iter()
                .flatten()
                .filter(|((_, id), _)| *id == ctx.id())
                .map(|((w, _), t)| (*w, t.clone()))
                .collect::<Vec<_>>()
        });
        ensure!(!kv.is_empty(), "missing warm cross-attention projections");
        let x = x.copy()?;
        let emb = emb.copy()?;
        let output = Tensor::zeros(x.shape(), DType::F32, x.device())?;
        stream.synchronize()?;
        let start = Instant::now();
        let graph = record(stream, || {
            let out = unet.forward_embedded(&x, &emb, ctx, None, None)?;
            ensure!(out.shape() == output.shape(), "unexpected UNet output shape");
            Ok(output.slice_set(&out, 0, 0)?)
        })?;
        eprintln!("[graph] captured {:?} in {:.3}s", x.dims(), start.elapsed().as_secs_f64());
        Ok(Self { stream: stream.clone(), graph, x, emb, output, context: Some(key), ctx_shape: ctx.dims().to_vec(), kv })
    }

    fn refresh(&mut self, ctx: &Tensor, key: ContextKey) -> Result<()> {
        // a copy that fails partway must not leave the old prompt's name on mixed contents
        self.context = None;
        KV.with(|cell| -> Result<()> {
            let cache = cell.borrow();
            let cache = cache.as_ref().context("missing KV cache")?;
            for (id, dst) in &self.kv {
                let src = cache.get(&(*id, ctx.id())).context("missing prompt projection")?;
                ensure!(src.shape() == dst.shape(), "changed prompt projection shape");
                dst.slice_set(src, 0, 0)?;
            }
            Ok(())
        })?;
        self.context = Some(key);
        Ok(())
    }
}

impl Unet {
    pub(crate) fn drop_graphs(&mut self) {
        self.replay = Cache::default();
    }

    /// Called after the sampler synchronizes, before allocating VAE buffers.
    pub(crate) fn trim_graphs(&self) {
        if let Some(entry) = self.replay.entries.borrow().first() {
            trim(&entry.stream);
        }
    }

    pub(crate) fn forward_graph(&self, x: &Tensor, t: &[f32], ctx: &Tensor, y: &Tensor, key: ContextKey, dev: &Device) -> Result<Tensor> {
        let eager = || self.forward(x, t, ctx, y, dev);
        let Device::Cuda(device) = dev else { return eager() };
        let stream = device.cuda_stream();
        if self.replay.disabled.get()
            || !eligible(x.dims4()?, x.dtype())
            || !x.is_contiguous()
            || !stream.context().has_async_alloc()
            || stream.context().is_managing_stream_synchronization()
        {
            return eager();
        }
        let mut entries = self.replay.entries.borrow_mut();
        let index = entries.iter().position(|r| r.x.shape() == x.shape() && r.ctx_shape == ctx.dims());
        let refresh = index.is_none_or(|i| entries[i].context != Some(key));
        // Warm all plans and projection tensors before starting capture.
        // A new prompt of the same length must also populate its own K/V
        // cache before copying anything into the recorded addresses.
        if refresh && !KV.with(|cell| cell.borrow().as_ref().is_some_and(|m| m.keys().any(|(_, id)| *id == ctx.id()))) {
            if self.prepare_projections {
                let layers = self.input.iter().flatten().chain(&self.middle).chain(self.output.iter().flatten());
                let projections = layers
                    .filter_map(|layer| match layer {
                        super::Layer::Attn(t) => Some(t.blocks.iter()),
                        _ => None,
                    })
                    .flatten()
                    .flat_map(|b| [&b.attn2.k, &b.attn2.v]);
                prepare_context(ctx, projections)?;
            }
            return eager();
        }
        let emb = self.embedding(t, x.dtype(), y, dev)?;
        let entry = if let Some(index) = index {
            let entry = &mut entries[index];
            if refresh {
                entry.refresh(ctx, key)?;
            }
            entry.x.slice_set(x, 0, 0)?;
            entry.emb.slice_set(&emb, 0, 0)?;
            entry
        } else {
            if entries.len() == 2 {
                entries.remove(0);
            }
            match Replay::capture(self, x, &emb, ctx, key, &stream) {
                Ok(captured) => entries.push(captured),
                Err(e) => {
                    self.replay.disabled.set(true);
                    entries.clear();
                    stream.synchronize()?;
                    trim(&stream);
                    eprintln!("[graph] capture disabled: {e:#}");
                    return eager();
                }
            }
            entries.last_mut().unwrap()
        };
        entry.graph.launch()?;
        Ok(entry.output.copy()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn early_projections_are_scoped_to_one_prompt_and_sampler() -> Result<()> {
        use super::super::{project_ctx, KvCache, Linear};
        let dev = &Device::Cpu;
        let x = Tensor::from_vec(vec![1., 2., 3., 4_f32], (1, 2, 2), dev)?;
        let v = Tensor::from_vec(vec![4., 3., 2., 1_f32], (1, 2, 2), dev)?;
        let k = Linear { w: Tensor::from_vec(vec![1., 0., 0., 2_f32], (2, 2), dev)?, b: None };
        let value = Linear { w: Tensor::from_vec(vec![0., 1., 3., 0_f32], (2, 2), dev)?, b: None };
        prepare_context(&x, [&k, &value].into_iter())?;
        assert!(KV.with(|c| c.borrow().is_none()));
        {
            let _cache = KvCache::begin();
            prepare_context(&x, [&k, &value].into_iter())?;
            let ids = KV.with(|c| {
                let cache = c.borrow();
                let keys = cache.as_ref().unwrap();
                assert_eq!(keys.len(), 2);
                [keys[&(k.w.id(), x.id())].id(), keys[&(value.w.id(), x.id())].id()]
            });
            assert_eq!(project_ctx(&k, &x)?.id(), ids[0]);
            assert_eq!(project_ctx(&value, &x)?.id(), ids[1]);
            assert_eq!(project_ctx(&value, &x)?.flatten_all()?.to_vec1::<f32>()?, [2., 3., 4., 9.]);
            prepare_context(&v, [&k, &value].into_iter())?;
            assert_ne!(project_ctx(&k, &v)?.id(), ids[0]);
            assert_eq!(project_ctx(&k, &v)?.flatten_all()?.to_vec1::<f32>()?, [4., 6., 2., 2.]);
            assert_eq!(project_ctx(&k, &x)?.id(), ids[0]);
        }
        assert!(KV.with(|c| c.borrow().is_none()));
        Ok(())
    }

    #[test]
    fn graph_shapes_exclude_host_interpolation_and_mismatched_layouts() {
        for (h, w) in [(152, 104), (128, 128), (192, 192)] {
            assert!(eligible((2, 4, h, w), DType::F16));
            assert!(eligible((1, 4, h, w), DType::F16));
        }
        for shape in [(2, 4, 65, 98), (2, 4, 128, 126), (3, 4, 128, 128), (1, 9, 128, 128), (1, 4, 0, 64)] {
            assert!(!eligible(shape, DType::F16));
        }
        assert!(!eligible((2, 4, 128, 128), DType::F32));
    }

    #[test]
    #[ignore = "needs an idle CUDA device"]
    fn sdxl_cuda_capture_cleanup_and_replay() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let Device::Cuda(device) = &dev else { unreachable!() };
        let stream = device.cuda_stream();
        let x = Tensor::arange(0f32, 32., &dev)?;
        let input = x.copy()?;
        let output = Tensor::zeros(32, DType::F32, &dev)?;
        let forward = || -> Result<()> { Ok(output.slice_set(&crate::kernels::add(&input, &x)?, 0, 0)?) };
        forward()?;
        stream.synchronize()?;
        let failed = record(&stream, || {
            forward()?;
            anyhow::bail!("injected error");
        });
        assert!(failed.is_err());
        // Even a successful capture must not replay a temporary host pointer.
        let mut pinned = unsafe { stream.context().alloc_pinned::<u8>(32)? };
        let bytes = pinned.as_mut_slice()?;
        bytes.fill(1);
        let mut dst = unsafe { stream.alloc::<u8>(32)? };
        let transfer = record(&stream, || Ok(stream.memcpy_htod(&*bytes, &mut dst)?));
        let error = transfer.err().context("accepted a captured upload")?;
        assert!(error.to_string().contains("non-device transfer"), "{error:#}");
        let graph = record(&stream, forward)?;
        for value in [2f32, 5., -4.] {
            let src = Tensor::full(value, 32, &dev)?;
            input.slice_set(&src, 0, 0)?;
            graph.launch()?;
            let result = output.to_vec1::<f32>()?;
            assert_eq!(result, (0..32).map(|i| i as f32 + value).collect::<Vec<_>>());
        }
        drop(graph);
        stream.synchronize()?;
        trim(&stream);
        Ok(())
    }
}
