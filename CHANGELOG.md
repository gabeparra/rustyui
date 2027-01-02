# Changelog

All notable changes to rustyui are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Undo and redo in the node graph (**Undo**, `Ctrl+Z`, `Ctrl+Shift+Z`). They cover every edit, and
  bring back a graph that **Open**, **Default** or **Open graph** replaced
  ([#10](https://github.com/gabeparra/rustyui/issues/10)).
- **Stop** in the node graph's top bar, **Remove** on each waiting prompt, and **Cancel all**.
- The node graph outlines the nodes at fault in red, both when a graph is refused and when a render
  fails in one of them. A loop in the links is reported before anything is queued.
- `POST /rustyui/cancel` with `{"ids": [...]}` stops or unqueues each prompt, whichever it needs.
- A graph is checked when it arrives. A broken link, a missing model file, an unknown sampler or a
  number out of range is refused with a 400 and ComfyUI's `node_errors`, which name the node and the
  input. Some of these used to show up only after a full render.
- SDXL can replay eligible denoising steps with `--cuda-graph`, postpone decode with
  `--phased` and move patched UNet weights to host RAM with `--park-unet` or `--pin-unet`.
  Use `extra_data.rustyui_sdxl` to choose settings for an individual request.
- Optional SDXL checkpoint read-ahead and a bounded host cache. `POST /rustyui/offload`
  releases the GPU session while retaining cached checkpoint bytes.
- Optional precompiled SDXL kernels and experimental UNet, VAE, feed-forward and
  ESRGAN paths. See the [validation guide](docs/sdxl-validation.md) for checks and
  fallbacks. The approximate `--half-final` upscale is a separate opt-in.
- `scripts/install-deps.sh`, a host setup script that downloads and SHA-256-verifies Intel MKL
  2024.2.0 and IPP ICV 2026.0.0 (and optionally PyAV's FFmpeg 8.1.3 with `--with-ffmpeg`) into
  `~/.local`.
- Docker support in `dev/build-image.sh` and `dev/run.sh` (auto-detecting Docker or rootless
  Podman, matching host UID/GID) and pinned Bun 1.4.2 in `dev/Containerfile` so the container can
  build the editor too.
- `comfyui-rustyui/`, a ComfyUI node pack: a **Run on rustyui** node sends the workflow to
  rustyui-backend and shows the result in ComfyUI. On a loopback URL the pack starts
  `rustyui-backend` itself when nothing is answering, using ComfyUI's models and output folders.
- Updated README structure leading with benchmarks, Docker/Podman/host install paths, ComfyUI
  drop-in setup, first-picture steps, and ComfyUI's official editor (`comfyui-frontend-package`)
  served by the backend with `--frontend`.
- Nodes: `PreviewImage`, `ImageInvert`, `ImageBatch`, `EmptyImage`, `ImageCrop`,
  `RepeatImageBatch`, `ImageFlip`, `ImageRotate`, `ConditioningZeroOut`, `PrimitiveString`,
  `PrimitiveInt`, `PrimitiveFloat` and `PrimitiveBoolean`, each checked against ComfyUI.
- `debug-anima`, every stage of an Anima graph against a capture from ComfyUI.
- `CLIPTextEncodeSDXL`, `ImageScaleToTotalPixels`, `VAEEncodeForInpaint`, `LatentComposite`,
  `ImageCompositeMasked` and the deprecated `ControlNetApply`, checked against ComfyUI.
- `ImagePadForOutpaint`, `ConditioningAverage`, `LatentFlip`, `LatentRotate`, `LatentCrop`,
  `LatentBlend`, `LatentAdd`, `LatentSubtract` and `LatentMultiply`, checked against ComfyUI.
- `LatentAdd` and `LatentSubtract` of two latent sizes, the second resized as ComfyUI resizes it.
- `ConditioningSetTimestepRange` for SDXL, checked against ComfyUI.
- `RepeatLatentBatch`, checked against ComfyUI.
- `LatentFromBatch`, `LatentBatch`, `BatchLatentsNode` and `LatentBatchSeedBehavior` for SDXL, with the
  latent's `batch_index` picking each latent's noise as ComfyUI does, checked against ComfyUI.
- Anima: batches of more than one picture, denoise below 1, `KSamplerAdvanced`, and a second pass
  on an earlier Anima sampler's latent, with `LatentUpscale` and `LatentUpscaleBy` on Anima's
  latents, checked against ComfyUI. The Wan VAE decodes a batch in the groups ComfyUI's memory
  estimate makes, since at some sizes cuDNN gives a group of pictures other bits than one at a time.
- `VAEDecodeTiled` and `VAEEncodeTiled` for SDXL, every pixel and latent value ComfyUI's: the
  tiles' feathered blend follows `comfy.utils.tiled_scale` in f32 on the host, as ComfyUI runs it on
  the CPU. `VAEDecodeTiled` decodes Anima's latents too, in the one pass of tiles
  `decode_tiled_3d` makes for the Wan 2.1 VAE.
- `LatentCompositeMasked`, `ThresholdMask`, `CropMask` and `ImageColorToMask`, checked against ComfyUI.
- `ImageScale`'s `center` crop, and its width or height of 0 that keeps the picture's aspect.
- `nearest-exact` in `ImageScale`, `ImageScaleBy` and `ImageScaleToTotalPixels`.
- `ImageBlend` in all six modes, checked against ComfyUI. Its `soft_light` takes the square root
  from MKL's `vmsSqrt` as torch's CPU kernel does, since that is an ulp from `sqrt` for about one
  value in five.
- `bicubic` in `LatentUpscale` and `LatentUpscaleBy`, and `LatentBlend` of two latent sizes, as torch's
  CPU kernel computes it.
- `bicubic` in `ImageScale`, `ImageScaleBy` and `ImageScaleToTotalPixels`.
- `KSamplerAdvanced` for SDXL: start and end steps, noise off and leftover noise, as two-pass
  workflows use it.
- LTX-2.3: `LTXVAddGuide`'s `attention_mask` and IC-LoRA parameters (`GetICLoRAParameters`, an
  IC-LoRA's `reference_downscale_factor`).
- LTX-2.3: CFG above 1 together with image guides (`LTXVAddGuide` with `CFGGuider` or
  `LTXVDualCFGGuider`), the negative and the prompt as one batch as ComfyUI's server runs them.

### Fixed

- v-prediction SDXL checkpoints render as in ComfyUI, zero terminal SNR included. They came
  out as noise before. EDM checkpoints are refused instead of rendering noise.
- A graph that loops back on itself is refused with a 400. It could overflow the stack and
  end the server. So could a loop among nodes the output does not need, or a very long
  chain of nodes. Those render now, up to 5,000 nodes in a row.
- A denoise so small that its whole schedule would not fit in memory is refused.
- A stop sent just as a prompt starts is no longer lost.
- Videos in the graph view's queue and viewer keep to their frames.
- The node graph starts by itself once the backend answers. If the backend was away when the page
  opened, the editor used to stay dead until a reload.
- A picture, a progress outline or an error goes on the graph that was queued, not on another one
  opened since. Node ids repeat between graphs.
- Queueing during a slow poll no longer leaves a second polling loop running.
- A file that holds no graph leaves the open one as it was.
- A number sent as `832.0` or `"832"` is read as 832. It used to fail mid-render as not a whole
  number.
- A prompt that is taken off the queue, stopped while it waits for the card, or lost to a crashed
  worker now ends in `/history` too, so a script waiting on `/history/<id>` sees it end. It ends as
  an `error`, as in ComfyUI, with `cancelled: true` in `/rustyui/history` when someone stopped it.
- `POST /free` sent while prompts wait frees the card before the next one starts, and does nothing
  to the next render when no model is loaded.
- A `history.json` that cannot be read is set aside under another name instead of being replaced by
  an empty one. Saves reach the disk before they take the old file's place, and a full list drops
  finished prompts before ones still waiting.
- SDXL tracks CLIP LoRA rounding and the sampling schedule with the checkpoint loader.
  `--independent` starts each graph with a fresh schedule while preserving the order of
  samplers within a graph.
- SDXL: a prompt with weights (`(word:1.2)`) or longer than one 77-token chunk runs CLIP on more
  than one sequence, and the attention read its causal mask past the end for every sequence after
  the first (the mask's batch stride was its size, where torch's expand makes it 0). Such prompts
  now give ComfyUI's pictures again.
- LTX-2.3: the published fp8 DiT (Kijai's `fp8_scaled` file) gives ComfyUI's frames and sound. Its
  audio and cross-modal layers ask for full-precision multiplies, which rustyui ran in fp8.
- Anima: a prompt under 64 tokens ran Qwen3's attention on the memory-efficient kernel where
  ComfyUI's torch takes its math path, which moved every picture (PSNR 31.5 dB against ComfyUI's).
  Anima's pictures are now ComfyUI's, value for value.
- A prompt sent from inside a running ComfyUI no longer waits for ComfyUI's queue to empty, which
  holds that very prompt.

### Removed

- The copy of ComfyUI's editor (ComfyUI_frontend v1.55.14, `ui/`). The repository no longer
  includes it, and building no longer needs pnpm.

### Changed

- A prompt that has waited 30 minutes for a busy ComfyUI on the same card fails and says so. It used
  to start anyway, beside ComfyUI's own work. The prompt writer's limit is now 40 minutes, that wait
  included, and a request that runs out of time leaves the queue.
- The queue panel loads small thumbnails instead of every full picture. A hidden node-graph tab
  stops polling an idle backend, so the backend can exit.
- SDXL releases unused text and image tensors earlier. ESRGAN reuses tile storage,
  reads a PyTorch archive directory once per bulk load and can keep supported image
  reductions on the GPU.
- rustyui's own editor is served at `/` (the node graph at `/#graph`); `/simple/` redirects there.
  `--frontend DIR` serves a folder at `/` as before, so point it at `frontend/dist` rather than
  `ui/dist`.
- SDXL is faster with the same output: on an RTX 4090 a warm run takes 87 to 92 percent of ComfyUI's
  time and the sampling steps 93 percent (they took 106 percent before), from faster adds, norms,
  GEGLU and layout copies, no zero-filling of buffers that are overwritten, and the prompt projected
  for cross-attention once a sampler run.
- LTX-2.3: the blocks of the 42 GB DiT that do not fit on a 24 GB card are streamed from page-locked
  memory one block ahead; the video decode and a new prompt let only the blocks they need leave the
  card; the video VAE loads in 0.08 s instead of 1 s. On an RTX 4090 the video example takes 35.5 s
  from process start against ComfyUI's 47.8 s and 15.6 s against 17.2 s for a repeat, with identical
  output.
- LTX-2.3: a sampling that runs out of memory part-way keeps more memory free and starts over
  instead of failing the job.
- LTX-2.3: Gemma 3's layers and the text projection stay in page-locked RAM between prompts and
  upload a layer ahead, and the DiT blocks that stay on the card are spread among the streamed ones.
  On an RTX 4090 against ComfyUI 0.39.0, with identical output, the video example takes 11.5 s
  against 12.5 s for a new seed and 13.0 s against 14.0 s for a new prompt (it trailed at 15.4 s),
  and its 8 steps 9.46 s (10.46 s before; ComfyUI 8.98 s).
- `dev/check.py` reads each graph's model files into the page cache before every turn, compares
  PreviewImage's pictures, and counts only the samplers' progress as sampling steps. It starts
  ComfyUI with a fixed `PYTHONHASHSEED` (`--comfy-hashseed`), records the order each engine ran its
  samplers in, and counts a cold run that differs only through that order apart, without failing.
- `debug-passes` checks the fast kernels bit for bit against the forms they replace.

### In progress

- LTX-2.3: the fp8 DiT with LoRAs runs but does not match ComfyUI yet.

## [0.1.0]

First release.

### Added

- `rustyui-backend`: runs ComfyUI API graphs in Rust on candle and answers ComfyUI's HTTP API and
  websocket (`/prompt`, `/queue`, `/history`, `/jobs`, `/object_info`, `/view`, `/upload/image`,
  `/interrupt`, `/free`, `/ws` and the user-data routes ComfyUI's editor uses), also under `/api/`.
- ComfyUI's editor (ComfyUI_frontend v1.55.14) served at `/`, and a simple Forge-style editor with a
  node-graph view at `/simple/`, both compiled into the binary.
- SDXL: text to image, img2img, inpainting, the hires fix, LoRAs, textual-inversion embeddings,
  regional prompts, per-prompt LoRA hooks and ControlNet, matching ComfyUI's output bit for bit on
  the reference setup.
- Samplers `euler`, `euler_ancestral`, `euler_ancestral_cfg_pp`, `dpmpp_2m`, `dpmpp_2m_sde`,
  `dpmpp_2m_sde_gpu` and `er_sde`; schedulers `simple`, `normal`, `karras`, `sgm_uniform` and `beta`.
- LTX-2.3 text to video and image to video with sound, through ComfyUI's LTX nodes: guides,
  latent upscalers, LoRAs, the video and audio VAEs, and MP4 output identical to ComfyUI's.
- Nodes ported from KJNodes, ComfyUI-Frame-Interpolation (RIFE), comfyui_controlnet_aux (Depth
  Anything V2, Canny), ComfyUI-RMBG (SAM 3), ComfyUI-Impact-Pack (detailer) and
  ComfyUI-TiledAttentionCouple.
- PyTorch's CPU and CUDA `randn`, torchsde's Brownian tree, and torch's CPU math (through Intel
  MKL) reproduced, so seeds and sigma schedules match ComfyUI's.
- FlashAttention-2, cuDNN graphs, cuBLASLt, torch's memory-efficient attention, comfy_kitchen's
  kernels and fused kernels written to PyTorch's arithmetic.
- PNG and MP4 outputs that carry their graph, as ComfyUI writes them.
- Loopback-only serving with Host, Origin and Sec-Fetch-Site checks.
- systemd socket activation, idle model release and idle exit.
- Optional prompt writer (`--writer`) on a GGUF Gemma 3 instruct model, and optional mirroring of
  renders to another machine (`--mirror`).
- A pinned development container (`dev/`) and the capture scripts that check rustyui against
  ComfyUI (`backend/refs/`).
