<div align="center">

# rustyui

**ComfyUI's engine, rebuilt in Rust on [candle](https://github.com/huggingface/candle). Same pixels, aiming to be faster.**

[![CI](https://github.com/gabeparra/rustyui/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/gabeparra/rustyui/actions/workflows/ci.yml)
[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue.svg)](LICENSE)

![rustyui's node-graph editor after a render, the picture in its queue panel](docs/simple.png)

</div>

rustyui runs ComfyUI's node graphs on the GPU without Python, PyTorch or ComfyUI installed. It
answers ComfyUI's HTTP API and websocket, reads a models folder laid out like ComfyUI's, and writes
pictures and videos that carry their graph the way ComfyUI's do. A graph rendered in rustyui and in
ComfyUI gives the same output: for the graphs listed in [How it matches ComfyUI](#how-it-matches-comfyui),
the same pixels, bit for bit, on the reference setup described there.

rustyui is an independent project, not affiliated with or endorsed by Comfy-Org (see
[Relationship to ComfyUI](#relationship-to-comfyui)).

## Ways to use it

The engine is **`rustyui-backend`** (`backend/`): one binary that loads the models, runs ComfyUI
API graphs and answers ComfyUI's HTTP API on `http://127.0.0.1:8190`. Build it once (see
[Installing](#installing)), then drive it whichever way suits you:

| | What you get | Setup |
|---|---|---|
| **Inside ComfyUI** | Keep ComfyUI, its editor, models and workflows untouched. Add one node, **Run on rustyui**, and queue. The node auto-starts `rustyui-backend` on demand and unloads after idle; turn it off to render in ComfyUI again | symlink [`comfyui-rustyui/`](comfyui-rustyui/README.md): [Inside ComfyUI](#inside-comfyui) |
| **rustyui's own editor** | A Forge-style form at `/` and a node graph at `/#graph` (`frontend/`), compiled into the binary | built in: [The editor](#the-editor) |
| **ComfyUI's editor, no ComfyUI** | ComfyUI's official editor served by the engine, without installing ComfyUI | one pip package: [ComfyUI's editor without ComfyUI](#comfyuis-editor-without-comfyui) |
| **Scripts and API clients** | Anything that speaks ComfyUI's API: `curl`, Python scripts, other front ends | built in: [API](#api) |

The repository holds no copy of ComfyUI or of its editor.

## Benchmarks

Measured on 2026-12-03 on an RTX 4090 (24 GB), rustyui at commit `40082ba` against ComfyUI 0.39.0
(torch 2.11.0+cu130, default flags) via [`dev/check.py`](dev/check.py). Same graph, seed and files
in both, and every output verified identical (every pixel, video frame and sound sample). Median of
three runs; "Cold" means from process start to finished file with models in the page cache.

| Workflow (RTX 4090) | Cold (ComfyUI / rustyui) | Warm, new seed | Sampling steps |
|---|---:|---:|---:|
| SDXL [`lighthouse.png`](docs/examples/lighthouse.png), 1216x832, 30 steps | 9.8 s / **4.1 s** | 3.27 s / **2.88 s** | 2.89 s / **2.69 s** |
| SDXL two LoRAs, 1024x1792, 30 steps | 13.2 s / **6.6 s** | 5.81 s / **5.17 s** | 5.17 s / **4.84 s** |
| SDXL [`lighthouse-hires.json`](docs/examples/lighthouse-hires.json), to 1824x1248 | 16.4 s / **10.7 s** | 9.30 s / **8.50 s** | 6.11 s / **5.72 s** |
| Anima, 1024x1024, 30 steps (`anima-base-v1.0`) | 13.5 s / **8.0 s** | 6.62 s / 6.69 s | 6.36 s / 6.39 s |
| LTX-2.3 i2v fp8, 640x448, 153 frames, 8 steps | 27.6 s / **15.6 s** | 10.1 s / **9.1 s** | 6.91 s / 7.14 s |
| LTX-2.3 i2v bf16, 640x448, 153 frames, 8 steps | 32.2 s / **21.7 s** | 12.5 s / **11.5 s** | 8.98 s / 9.46 s |
| LTX-2.3 i2v bf16 + LoRA (0.8) | 40.9 s / **33.9 s** | 16.7 s / **11.9 s** | 9.80 s / **9.47 s** |

From a cold start rustyui finishes in 42 to 65 percent of ComfyUI's time on SDXL and Anima (and
57 to 83 percent on LTX-2.3). Warm SDXL runs take 88 to 91 percent of ComfyUI's time. Anima's steps
take the same time in both. LTX sampling without LoRAs is 3 to 5 percent behind because ComfyUI 0.39
replays each DiT block as a CUDA graph. See [Performance](#performance) for VRAM release times and
the full breakdown.

## Installing

Linux on x86-64 and an NVIDIA GPU of compute capability 8.9 (RTX 40 series). There are no prebuilt
release binaries or published container images: Intel MKL and IPP ICV are linked statically under
Intel's own licences, so you build locally. See [Build details](#build-details) for individual
versions and build variables.

### Docker (recommended)

Needs Docker, the NVIDIA driver and the NVIDIA Container Toolkit. The pinned image in
[`dev/`](dev/README.md) bundles CUDA 12.9, cuDNN 9.19, Intel MKL 2024.2.0, IPP ICV 2026.0.0, PyAV
FFmpeg 8.1.3, Rust 1.99.0, Node 22 and Bun 1.4.2, built locally on your machine (do not publish the
image).

```bash
git clone https://github.com/gabeparra/rustyui.git && cd rustyui
dev/build-image.sh              # uses docker (or podman) automatically
dev/run.sh sh -c 'cd frontend && bun install --frozen-lockfile && bun run build'
dev/run.sh cargo build --release
dev/run.sh target-dev/release/rustyui-backend serve \
  --models "$HOME/ComfyUI/models" --out ./output
```

Open **http://127.0.0.1:8190** for the form, or **http://127.0.0.1:8190/#graph** for the node
graph. The first Rust build compiles the FlashAttention kernels (about 15 minutes); later rebuilds
take seconds. On a card with less memory, pass `--no-video` to leave video nodes out.

### Podman (rootless)

Same pinned image, rootless. Run `dev/setup-gpu.sh` once to generate the NVIDIA CDI spec for
rootless Podman, then run the exact same commands above with `CONTAINER_ENGINE=podman` (or without
setting it when only Podman is installed):

```bash
dev/setup-gpu.sh
CONTAINER_ENGINE=podman dev/build-image.sh
CONTAINER_ENGINE=podman dev/run.sh sh -c 'cd frontend && bun install --frozen-lockfile && bun run build'
CONTAINER_ENGINE=podman dev/run.sh cargo build --release
CONTAINER_ENGINE=podman dev/run.sh target-dev/release/rustyui-backend serve \
  --models "$HOME/ComfyUI/models" --out ./output
```

### Host build

Requires CUDA 12.9, cuDNN 9.19, Rust 1.99.0 (pinned by `rust-toolchain.toml`), `cmake`,
[bun](https://bun.sh) and Node.js 22 or newer on the host. [`scripts/install-deps.sh`](scripts/install-deps.sh)
downloads and SHA-256-verifies Intel MKL 2024.2.0 and IPP ICV 2026.0.0 into `~/.local`, where the
build looks first (pass `--with-ffmpeg` to also fetch PyAV's FFmpeg 8.1.3 libraries for video):

```bash
git clone https://github.com/gabeparra/rustyui.git && cd rustyui
./scripts/install-deps.sh
(cd frontend && bun install --frozen-lockfile && bun run build)
cargo build --release
./target/release/rustyui-backend serve --models /path/to/ComfyUI/models --out ./output
```

### Inside ComfyUI

Keep an existing ComfyUI install, its workflows, models and output folder untouched. The node pack
in [`comfyui-rustyui/`](comfyui-rustyui/README.md) adds one node, **Run on rustyui**. Link it into
`custom_nodes/` and restart ComfyUI:

```bash
ln -s ~/rustyui/comfyui-rustyui /path/to/ComfyUI/custom_nodes/comfyui-rustyui
```

Add **Run on rustyui** to a workflow and queue as usual. You do not need to start `rustyui-backend`
by hand: on a loopback URL, the node pack unloads ComfyUI's models, starts a host-built
`rustyui-backend` with ComfyUI's own `models/` and `output/` folders, renders, and shows the
pictures or video on that node and in ComfyUI's queue. The started backend unloads after 90 s idle
and exits after 120 s idle. Turn the node off to render in ComfyUI again.

Auto-start looks for `rustyui-backend` in `RUSTYUI_BACKEND`, `PATH`, `~/.local/bin/rustyui-backend`,
or a symlinked checkout's `target/release/` or `target-dev/release/`. If you already run the
backend inside Docker/Podman (`dev/run.sh ... serve`) or under systemd
([Running as a service](#running-as-a-service)), the node detects it on `127.0.0.1:8190` and uses
it without starting a second copy. The whole workflow runs in rustyui, so every node in it must be
one rustyui supports ([Supported nodes](#supported-nodes)); any other node is refused with its name.
See [`comfyui-rustyui/README.md`](comfyui-rustyui/README.md) for details.

## First picture

Put any SDXL checkpoint (for example Juggernaut XL v9) in `models/checkpoints/`, open
**http://127.0.0.1:8190**, pick the checkpoint and click **Queue**. Or open
**http://127.0.0.1:8190/#graph** and drop [`docs/examples/lighthouse.png`](docs/examples/lighthouse.png)
onto the canvas: every PNG carries its full ComfyUI graph. On an RTX 4090 (1216x832,
`dpmpp_2m karras`, 30 steps), rustyui and ComfyUI 0.39.0 wrote the exact same 1,011,712 pixels.
API graphs for text to image, LoRA and hires-fix live in [`examples/`](examples).

## Status

rustyui is a work in progress, developed and tested on Linux with NVIDIA GPUs (compute capability
8.9, mostly an RTX 4090 and an RTX 4070 Ti SUPER); other setups are untested.

- **Works today:** SDXL end to end (text to image, img2img, inpainting, the hires fix, LoRAs,
  embeddings, regional prompts, ControlNet, DetailerForEach, SAM 3 and the other nodes listed under
  [Supported nodes](#supported-nodes)), Anima text to image and hires, ComfyUI's HTTP API and
  websocket, the built-in editor, the ComfyUI drop-in node with auto-start, and the LTX-2.3
  workflows described under [How it matches ComfyUI](#how-it-matches-comfyui).
- **Partial:** LTX-2.3 (`t2v` from the command line is silent; the published fp8 DiT with LoRAs
  runs but does not match ComfyUI, without them it does) and Anima (no LoRAs on the text encoder,
  no picture encoded by the VAE, so no img2img or inpainting yet).
- **Not there yet:** other model families (SD 1.5, SD3, Flux and so on), any node not listed, and
  anything that is not Linux and NVIDIA. See [Limitations and roadmap](#limitations-and-roadmap).
- Source-only; expect rough edges and changes.

## Features

- **ComfyUI's formats.** Opens and saves ComfyUI workflows and API graphs. Every PNG carries
  ComfyUI's `prompt` text chunk, and `workflow` when the editor sends one, so a picture dropped on
  the node graph, or on ComfyUI, reopens its graph.
- **ComfyUI's API.** `/prompt`, `/queue`, `/history`, `/jobs`, `/object_info`, `/view`,
  `/upload/image`, `/interrupt`, `/free` and the rest, also under `/api/`, plus the websocket
  `/ws` with ComfyUI's events. Existing clients and scripts work unchanged.
- **Checked before it runs.** A graph with a broken link, a missing model or a number out of range is
  refused as it arrives, with the node and the input at fault, not halfway through a render.
- **ComfyUI's results.** Seeds, prompt weighting, sigma schedules, samplers, LoRA folding,
  upscaling and VAE rounding follow ComfyUI's arithmetic, kernel for kernel where it matters.
- **SDXL, end to end.** Text to image, img2img, inpainting, the hires fix, LoRAs, textual-inversion
  embeddings, regional prompts and per-prompt LoRA hooks, ControlNet, a detailer, tiled prompts.
- **SDXL memory and speed settings.** Keep or park the UNet between renders, decode after all the
  sampling, cache checkpoints in RAM, or replay the denoiser as a CUDA graph, for the whole server or
  for one request. All are off by default: see [SDXL image options](#sdxl-image-options).
- **LTX-2.3 video (in progress).** Text to video and image to video with sound, through ComfyUI's
  own LTX nodes, guides, latent upscalers and LoRAs.
- **Custom node packs, ported natively.** Selected nodes from KJNodes, ComfyUI-Frame-Interpolation,
  comfyui_controlnet_aux, ComfyUI-RMBG, ComfyUI-Impact-Pack and ComfyUI-TiledAttentionCouple, in
  Rust, under their own names.
- **Light on the machine.** Image models kept in VRAM only while there is room, weights read
  straight from the file through page-locked memory, models unloaded after 90 s without work.
  Under systemd socket activation the process starts on the first request and exits when idle.
- **Loopback only.** Listens on `127.0.0.1` and refuses cross-site, DNS-rebinding and
  foreign-origin requests from browsers.
- **Optional prompt writer.** Point `--writer` at any GGUF Gemma 3 instruct model and the backend
  turns a short idea into a full tag-style prompt, on the same GPU. With a 12B Q6_K file it needs about 10 GB
  of GPU memory (measured on an RTX 4090).

## Examples

<table>
<tr>
<td width="50%"><a href="docs/examples/lighthouse.png"><img src="docs/examples/lighthouse.png" alt="a lighthouse on a rocky shore at dawn"></a></td>
<td width="50%"><a href="docs/examples/lighthouse-hires.json"><img src="docs/examples/lighthouse-hires.jpg" alt="the same picture with a hires fix"></a></td>
</tr>
<tr>
<td><a href="docs/examples/lighthouse.png"><code>lighthouse.png</code></a>: an SDXL checkpoint
(Juggernaut XL v9), 1216x832, dpmpp_2m karras, 30 steps. The PNG holds its graph: drop it on
the node graph, or on ComfyUI. It is rustyui's render on an RTX 4090; ComfyUI 0.39.0 (default
flags) rendered the same graph with the same checkpoint file to identical pixels, all 1,011,712
of them.</td>
<td><a href="docs/examples/lighthouse-hires.json"><code>lighthouse-hires.json</code></a>: the same
with a hires fix (Remacri x4, lanczos down to 1824x1248, a second pass at denoise 0.4), as an API
graph. The picture is rustyui's render at half size (912x624); at 1824x1248 it too was identical
to ComfyUI's, all 6,829,056 values.</td>
</tr>
</table>

<img src="docs/examples/lighthouse-i2v.webp" alt="five seconds of video made from the lighthouse picture" />

Image to video with LTX-2.3 from the same picture:

```bash
rustyui-backend i2v docs/examples/lighthouse.png "Waves roll in and break against the rocks below the \
lighthouse as the dawn light slowly brightens. Gulls glide past the tower. The camera holds still." \
  --width 640 --height 448 --frames 153 --seed 42
```

153 frames at 30 fps, 21 s on an RTX 4090 from the command to the MP4 with the files listed under
[Supported models](#supported-models) and the files in the page cache (shown above at half the frame
rate, 480 px wide). The DiT there is 42 GB in bf16, so 21 of its 48 blocks stay on the 24 GB card and
the rest stream from page-locked RAM; the 8 steps take 9.6 s of the 21. ComfyUI 0.39.0 renders the
same graph to the same frames and the same H.264 packets.

The [`examples/`](examples) folder holds ComfyUI API graphs for text to image, LoRA and a hires-fix
pass. Change `ckpt_name` and `lora_name` to files you have.

## Supported models

| Model | Status |
|---|---|
| SDXL checkpoints, including fine-tunes | Supported, epsilon and v-prediction (with or without zero terminal SNR, read from the file as ComfyUI does). EDM models such as Playground v2.5 are refused |
| kohya-format LoRAs (SDXL; LTX-2.3 DiT) | Supported, under the model's own module names or diffusers' |
| Textual-inversion embeddings (SDXL) | Supported |
| ESRGAN-family upscalers, old layout (such as Remacri) | Supported |
| SDXL ControlNets in diffusers' layout | Supported; Union ProMax is the one checked against ComfyUI |
| Depth Anything V2 (Small, Base, Large) | Supported, as comfyui_controlnet_aux's preprocessor |
| SAM 3 | Supported, as ComfyUI-RMBG's SAM3Segment |
| RIFE 4.7 and 4.9 | Supported, as ComfyUI-Frame-Interpolation's RIFE VFI |
| LTX-2.3 audio-video (distilled DiT, Gemma 3 text encoder, video and audio VAEs, latent upscalers) | In progress: the workflows below match ComfyUI, from the bf16 DiT or the fp8 one; the fp8 one with LoRAs does not yet |
| Anima (DiT, Qwen3-0.6B text encoder, Wan 2.1 VAE) | Text to image, batches and two-pass (hires) graphs, matching ComfyUI (see the Anima nodes below) |
| Gemma 3 instruct, GGUF | Optional, for the prompt writer only |

Models are read from a folder laid out like ComfyUI's `models/`, by the names a graph uses:
`checkpoints/`, `loras/`, `embeddings/`, `upscale_models/`, `vae/`, `text_encoders/`, `clip/`,
`diffusion_models/` (or `unet/`), `controlnet/`, `latent_upscale_models/`, `depth_anything/`,
`sam3/sam3.pt`. Point rustyui at an existing ComfyUI install's `models/` and it finds everything
there. The `input/`, `temp/` and `user/` folders are read beside it, as ComfyUI keeps them.

The `t2v` and `i2v` commands load LTX-2.3 from fixed names:

| File | Use |
|---|---|
| `checkpoints/ltx-2.3-distilled.safetensors` | the distilled DiT |
| `checkpoints/ltx-2.3-text-projection.safetensors` | the text projection and connectors |
| `text_encoders/gemma_3_12B_it_fp4_mixed.safetensors` | Gemma 3, the text encoder |
| `vae/ltx-2.3-video-vae.safetensors` | the video VAE |
| `checkpoints/ltx-2.3-audio-vae.safetensors` | the audio VAE and vocoder |

In a graph, the loader nodes name the files, as in ComfyUI.

These are published files under those names. This is what rustyui was checked with, on an RTX 4090
against ComfyUI 0.39.0 (sizes and sha256 are the Hub's):

| Name here | Published file | Licence |
|---|---|---|
| `ltx-2.3-distilled.safetensors` | [Kijai/LTX2.3_comfy](https://huggingface.co/Kijai/LTX2.3_comfy), `diffusion_models/ltx-2.3-22b-distilled-1.1_transformer_only_bf16.safetensors` (Lightricks' distilled 1.1 DiT alone, bf16, 42 GB) | LTX-2 Community License |
| `ltx-2.3-text-projection.safetensors` | the same repository, `text_encoders/ltx-2.3_text_projection_bf16.safetensors` | LTX-2 Community License |
| `ltx-2.3-video-vae.safetensors` | the same repository, `vae/LTX23_video_vae_bf16.safetensors` | LTX-2 Community License |
| `ltx-2.3-audio-vae.safetensors` | the same repository, `vae/LTX23_audio_vae_bf16.safetensors` | LTX-2 Community License |
| `gemma_3_12B_it_fp4_mixed.safetensors` | [Comfy-Org/ltx-2](https://huggingface.co/Comfy-Org/ltx-2), `split_files/text_encoders/gemma_3_12B_it_fp4_mixed.safetensors` | LTX-2 Community License, and Google's Gemma terms for the model inside |
| `ltx-2.3-spatial-upscaler-x2-1.1.safetensors`, `ltx-2.3-temporal-upscaler-x2-1.0.safetensors` | [Lightricks/LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3), same names | LTX-2 Community License |

The DiT file stores its scale-shift tables as f32; rustyui rounds them to bf16 when it loads them,
as ComfyUI does. The fp8 file of the same repository
(`ltx-2.3-22b-distilled-1.1_transformer_only_fp8_scaled.safetensors`, 25 GB) gives ComfyUI's
frames and sound too, on the example above and with guides: its video layers multiply in fp8 and
its audio and cross-modal layers in bf16 (`full_precision_matrix_mult`), as ComfyUI runs them.
With LoRAs on this file ComfyUI's numbers depend on which layers its DynamicVRAM keeps on the card
between calls, so they change from one ComfyUI start to the next (two starts of the same graph and
seed differed in 30.6 million of 42.3 million values, 2026-12-03; with `--disable-dynamic-vram` they
repeat exactly). rustyui does not reproduce either yet; use the bf16 file for LoRAs.

## Supported nodes

Each node is ComfyUI's, with the same class name, inputs, widget order, defaults and outputs. The
definitions the editor shows come from ComfyUI's own `/object_info`
([`backend/assets/comfy_object_info.json`](backend/assets/comfy_object_info.json)), with the
choices cut to what rustyui runs. A graph with any other node is refused before it starts, with the
node's name. Widget inputs take links from INT, FLOAT, STRING and BOOLEAN outputs, as in ComfyUI.

**Images (SDXL)**

| Node | Notes |
|---|---|
| `CheckpointLoaderSimple` | SDXL checkpoints |
| `LoraLoader`, `LoraLoaderModelOnly` | any number, each at its own strength |
| `CLIPSetLastLayer`, `CLIPTextEncode`, `ConditioningConcat`, `ConditioningAverage` | `(word:1.2)` weights, `embedding:name`, ComfyUI's 77-token chunks; two prompts of different lengths average as ComfyUI cuts or pads them |
| `CLIPTextEncodeSDXL` | a prompt for CLIP-G and one for CLIP-L (the shorter padded with the empty prompt's chunks), and the size, crop and target size SDXL is conditioned on |
| `EmptyLatentImage`, `VAEEncode`, `VAEDecode` | |
| `VAEDecodeTiled`, `VAEEncodeTiled` | ComfyUI's three passes of tiles (the tile, then halved one way and doubled the other), each tile run on the card and the feathered tiles blended in f32 on the host as ComfyUI blends them on the CPU. `VAEDecodeTiled` also decodes Anima's latents (below); not yet LTX-2.3's |
| `KSampler`, `KSamplerAdvanced` | samplers `euler`, `euler_ancestral`, `euler_ancestral_cfg_pp`, `dpmpp_2m`, `dpmpp_2m_sde`, `dpmpp_2m_sde_gpu`, `er_sde`; schedulers `simple`, `normal`, `karras`, `sgm_uniform`, `beta`; denoise below 1; the advanced node's start and end steps, noise off and leftover noise, for passes that hand a latent on |
| `LatentUpscale`, `LatentUpscaleBy` | `nearest-exact`, `bilinear`, `bicubic` (torch's CPU kernel, bit for bit) |
| `LatentFlip`, `LatentRotate`, `LatentCrop`, `LatentBlend`, `LatentAdd`, `LatentSubtract`, `LatentMultiply` | a noise mask passes through unchanged, as in ComfyUI; a second latent of another size is resized as ComfyUI resizes it (bicubic for `LatentBlend`, bilinear for `LatentAdd` and `LatentSubtract`, centre crop) |
| `RepeatLatentBatch`, `LatentFromBatch`, `LatentBatch`, `BatchLatentsNode`, `LatentBatchSeedBehavior` | batches of latents: copies (e.g. img2img variations from one picture), a slice of a batch, latents joined into one batch (later ones resized to the first's size as ComfyUI resizes them), and each latent's `batch_index`, which picks its noise from the seed as ComfyUI's `prepare_noise` does, so a latent taken from a batch renders as it did in the batch |
| `LoadImage`, `LoadImageMask`, `SetLatentNoiseMask`, `VAEEncodeForInpaint`, `ImagePadForOutpaint` | img2img, inpainting and outpainting (the padded picture's feathered mask into either masked encode) |
| `UpscaleModelLoader`, `ImageUpscaleWithModel` | tiled 512 px with 32 px of overlap, as `comfy.utils.tiled_scale` |
| `ImageScale`, `ImageScaleBy`, `ImageScaleToTotalPixels` | `nearest-exact`, `lanczos`, `bilinear`, `bicubic`; `ImageScale`'s centre crop, and a width or height of 0 for the picture's own aspect |
| `SaveImage`, `PreviewImage` | ComfyUI's file naming and PNG text chunks; a preview goes to `temp/` beside the models folder, as ComfyUI keeps it |

**Masks, regions and hooks (SDXL)**

| Node | Notes |
|---|---|
| `SolidMask`, `MaskComposite`, `FeatherMask`, `GrowMask`, `InvertMask`, `MaskToImage`, `ImageToMask`, `ThresholdMask`, `CropMask`, `ImageColorToMask` | |
| `ConditioningCombine`, `ConditioningSetMask` | a prompt over part of the picture |
| `ConditioningSetTimestepRange` | a prompt for part of the steps; a side left with no prompt at a step predicts zeros there, as ComfyUI's does |
| `CreateHookLora`, `CreateHookLoraModelOnly`, `CombineHooks2`, `SetClipHooks`, `ConditioningSetProperties`, `ConditioningSetPropertiesAndCombine` | a LoRA for some prompts only. Not yet: mask bounds, timestep ranges, `schedule_clip` |

**ControlNet and preprocessors (SDXL)**

| Node | Notes |
|---|---|
| `ControlNetLoader`, `SetUnionControlNetType`, `ControlNetApplyAdvanced`, `ControlNetApply` | one control picture per apply; applies chain; start and end percent; the old `ControlNetApply`'s control reaching the negative as ComfyUI hands it on |
| `Canny` | as kornia runs it |
| `DepthAnythingV2Preprocessor` (comfyui_controlnet_aux) | checkpoint in `models/depth_anything/` or the pack's `ckpts/depth-anything/` |

**Detailing and tiled prompts (SDXL)**

| Node | Notes |
|---|---|
| `DifferentialDiffusion` | |
| `ImpactGaussianBlurMask`, `MaskToSEGS`, `DetailerForEach` (ComfyUI-Impact-Pack) | each masked region cut out, enlarged to the guide size, inpainted and pasted back. Not yet: wildcards, detailer hooks, inpaint models, tiled VAE passes, the SDE samplers' own noise |
| `TiledAttentionCouplePrompt`, `TiledAttentionCoupleShuffle`, `TiledAttentionCouple` (ComfyUI-TiledAttentionCouple) | a base prompt and one prompt per tile, split at `BREAK` |
| `SAM3Segment` (ComfyUI-RMBG) | masks for a text prompt from `models/sam3/sam3.pt`. Not yet: background Color, the CPU device |

**Video (LTX-2.3)**

| Node | Notes |
|---|---|
| `LTXAVTextEncoderLoader`, `UNETLoader`, `VAELoader`, `LTXVAudioVAELoader`, `LoraLoaderModelOnly` | |
| `CLIPTextEncode`, `LTXVConditioning` | |
| `EmptyLTXVLatentVideo`, `LTXVEmptyLatentAudio`, `LTXVConcatAVLatent`, `LTXVSeparateAVLatent` | |
| `LTXVImgToVideo`, `LTXVImgToVideoInplace`, `LTXVPreprocess` | |
| `LTXVAddGuide`, `LTXVCropGuides`, `GetICLoRAParameters` | one picture per guide, with its `attention_mask` and an IC-LoRA's `reference_downscale_factor` (the guide encoded smaller and dilated onto the latent, only its grid's tokens entering the DiT) |
| `ModelSamplingLTXV`, `LTXVScheduler`, `ManualSigmas`, `RandomNoise`, `KSamplerSelect` | `euler`, `euler_ancestral` |
| `CFGGuider`, `LTXVDualCFGGuider`, `SamplerCustomAdvanced` | CFG above 1 runs batched, as ComfyUI's server does, guides included |
| `LatentUpscaleModelLoader`, `LTXVLatentUpsampler` | the x2 spatial and temporal upscalers |
| `VAEDecode`, `LTXVAudioVAEDecode` | |
| `CreateVideo`, `SaveVideo` | sRGB, 8 bit; H.264 and AAC in an MP4, with the graph inside |

**Anima**

`CLIPLoader` (Qwen3-0.6B), `UNETLoader`, `CLIPTextEncode`, `EmptyLatentImage`, `KSampler` and
`KSamplerAdvanced` (`euler` or `er_sde`; `simple` or `beta`), `VAELoader`, and `VAEDecode` and
`VAEDecodeTiled` (one pass of tiles, as ComfyUI tiles a video VAE) with the Wan 2.1 VAE. Checked
on an RTX 4090 against ComfyUI 0.39.0 with circlestone-labs' published `anima-base-v1.0`,
`qwen_3_06b_base` and `qwen_image_vae` files and two fine-tunes, at 1024x1024, 832x1216 and
1216x832, prompts of 1 to 121 tokens, CFG 3 to 4.5: every picture identical to ComfyUI's, and on
the way the text encoder, the LLM adapter, every DiT block, each sampler step and the VAE decode
(`debug-anima`). Batches, denoise below 1, `KSamplerAdvanced`'s step ranges and a second pass on
the first's latent, scaled with `LatentUpscale` or `LatentUpscaleBy` or not, give ComfyUI's pictures
too. Not yet: LoRAs on the text encoder, `VAEEncode` with the Wan VAE (img2img, inpainting).

**Utilities**

| Node | Notes |
|---|---|
| `GetImageSize`, `ImageFromBatch`, `ResizeImagesByLongerEdge`, `PreviewAny` | core |
| `ImageInvert`, `ImageBatch`, `EmptyImage`, `ImageCrop`, `RepeatImageBatch`, `ImageFlip`, `ImageRotate` | core; `ImageBatch` resizes its second picture to the first one's size as ComfyUI does (bilinear, centre crop) |
| `ImageCompositeMasked`, `LatentCompositeMasked`, `LatentComposite` | core, with masks, feathering and resize_source |
| `ImageBlend` | core, every mode; a second picture of another size resized as ComfyUI resizes it (bicubic, centre crop), and `soft_light`'s square root as torch's CPU takes it, from MKL |
| `ConditioningZeroOut` | SDXL and LTX-2.3 conditioning |
| `PrimitiveString`, `PrimitiveStringMultiline`, `PrimitiveInt`, `PrimitiveFloat`, `PrimitiveBoolean` | core |
| `ImageResizeKJv2`, `INTConstant`, `PathchSageAttentionKJ`, `PlaySoundKJ` (KJNodes) | `ImageResizeKJv2`: stretch, resize, crop, total_pixels. `PathchSageAttentionKJ` is accepted and disabled; `PlaySoundKJ` plays nothing yet |
| `RIFE VFI` (ComfyUI-Frame-Interpolation) | rife47 and rife49, float32, batch_size 1; checkpoints in `custom_nodes/ComfyUI-Frame-Interpolation/ckpts/rife/` beside the models folder |

## Build details

rustyui is built from source. See [Installing](#installing) above for the Docker, Podman and host
commands; this section lists each dependency, its build variable and optional precompiled kernel
features.

### Requirements

- Linux on x86-64 and an NVIDIA GPU of compute capability 8.9 (Ada Lovelace, such as the RTX 40
  series). The build targets `sm_89` by default and the fp8 kernels need it.
- The CUDA 12.9 toolkit with cuBLAS, cuRAND, NVRTC and the driver API. The tested set is
  conda-forge's packages, listed exactly in [`dev/cuda-12.9.lock`](dev/cuda-12.9.lock).
- cuDNN 9.19 (the libraries and headers of the `nvidia-cudnn-cu12==9.19.0.56` wheel, in a folder
  with `lib/` and `include/`), named by `CUDNN_ROOT`. A masked attention runs on cuDNN's
  runtime-compiled kernels, which NVRTC builds from the toolkit's `libnvrtc.so.12`.
- Intel oneAPI MKL 2024.2.0 and Intel IPP ICV 2026.0.0, static libraries, which you download
  yourself (or fetch with [`scripts/install-deps.sh`](scripts/install-deps.sh)). MKL supplies
  torch's CPU `exp` and `log` (the sigma schedules) and IPP the uint8 bicubic resize OpenCV hands
  to it (Depth Anything). Both are linked into the binary, so a machine that only runs rustyui
  needs nothing else installed. Follow
  [`third_party/intel-mkl/README.md`](third_party/intel-mkl/README.md) and
  [`third_party/intel-ippicv/README.md`](third_party/intel-ippicv/README.md), then point `MKLROOT`
  and `IPPICV_ROOT` at the unpacked copies if not in `~/.local`. The build stops with a message
  naming the missing file when either is not found.
- Rust 1.99.0, which [`rust-toolchain.toml`](rust-toolchain.toml) pins, and `cmake` (the
  sentencepiece crate builds with it).
- For the editor, [bun](https://bun.sh) (CI and the dev container pin 1.4.2) and Node.js 22 or newer.
- For video, the `ffmpeg` program. ComfyUI encodes through PyAV's own FFmpeg 8.1.2 libraries; with
  PyAV's build of those libraries (rustyui now fetches 8.1.3-1, since 8.1.2-1 was withdrawn; see [`third_party/ffmpeg-pyav/README.md`](third_party/ffmpeg-pyav/README.md) or pass `--with-ffmpeg` to `scripts/install-deps.sh`,
  located by `RUSTYUI_FFMPEG_LIB`) rustyui writes the same packets. Without them it uses the
  system's FFmpeg, whose AAC encoder can differ, and says so once.

Every tool above is pinned by version and checksum in the container under [`dev/`](dev/README.md),
which works with Docker and rootless Podman.

### Building

```bash
git clone https://github.com/gabeparra/rustyui.git && cd rustyui
./scripts/install-deps.sh
(cd frontend && bun install --frozen-lockfile && bun run build)
cargo build --release
cargo test --release -p rustyui-backend
```

The editor is built first, because the backend compiles in whatever `frontend/dist` holds. Without
it the backend still builds, and the editor's page says how to build it. The first build compiles
the FlashAttention kernels, about 15 minutes; after that a change rebuilds in seconds. Run the tests
with `-p rustyui-backend`: a plain `cargo test` also builds candle-flash-attn's own tests, which
fail.

Build variables:

| Variable | Use |
|---|---|
| `CUDA_ROOT` (or `CUDA_PATH`) | the CUDA toolkit. Otherwise the `nvcc` on `PATH`, then `~/.local/cuda-12.9`, then `/usr/local/cuda` |
| `CUDA_COMPUTE_CAP` | the target architecture, default `89` |
| `CUDNN_ROOT` | the cuDNN 9.19 folder (`lib/`, `include/`). Default `~/.local/cudnn-9.19.0-cu12`, else the CUDA toolkit's folder |
| `MKLROOT` | the unpacked MKL 2024.2 folder. Default `~/.local/intel-mkl-2024.2.0/opt/intel/oneapi/mkl/2024.2` |
| `IPPICV_ROOT` | the unpacked IPP ICV folder (`ippicv_lnx`). Default `~/.local/ippicv-2026.0.0/ippicv_lnx` |
| `RUSTYUI_HOST_CXX` | the host C++ compiler for the CUDA and C++ kernels. Default: conda's `x86_64-conda-linux-gnu-g++` inside the CUDA toolkit when there is one, else `g++` |
| `NVCC_PREPEND_FLAGS` | for example `-ccbin /path/to/g++-14` when the system compiler is newer than nvcc supports (candle's and FlashAttention's kernels read it too) |

The `~/.local` defaults are the layout the [`dev/`](dev/README.md) container installs.

### Precompile SDXL kernels

With an empty CUDA driver cache, the first request spends time compiling kernels. The optional
`precompile-sdxl` feature moves that work to the build machine for seven Candle modules and the
RustyUI and comfy_kitchen kernels. It bundles native GPU code and keeps PTX for fallback.

This build uses `ptxas` and links a build dependency against `libcudart`. Point `CUDA_ROOT` at
the toolkit and include its library directory in the host linker's search path. The CUDA 12.9
setup above uses these settings.

```bash
export CUDA_ROOT="$HOME/.local/cuda-12.9"
export LIBRARY_PATH="$CUDA_ROOT/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$CUDA_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cargo build --release --locked -p rustyui-backend --features precompile-sdxl
```

The executable is larger and the build takes longer. A populated driver cache already avoids
most of the first-request compilation cost. The feature leaves model loading, the sampling
schedule and CUDA Graph settings unchanged. Use a numeric `CUDA_COMPUTE_CAP` target. The
native path has been tested on Ada GPUs with compute capability 8.9.

The optional `fused-geglu` build feature also enables `precompile-sdxl`. It needs
a Python environment with Triton 3.6.0 at **build time**. Set
`RUSTYUI_TRITON_PYTHON` to that interpreter if it isn't `python3`. The build
compiles the projection for compute capability 8.9. It checks the kernel
interface and bundles the CUDA modules. Inference runs entirely in the backend.

```bash
CUDA_COMPUTE_CAP=89 cargo build --release --locked -p rustyui-backend --features fused-geglu
```

## Running

```bash
./target/release/rustyui-backend serve --models /path/to/ComfyUI/models --out /path/to/output
```

Open **http://127.0.0.1:8190** for the form, or **http://127.0.0.1:8190/#graph** for the node
graph. Pick a checkpoint and generate.

From a script, send what you would send ComfyUI:

```bash
curl -s http://127.0.0.1:8190/prompt -H 'Content-Type: application/json' \
  -d "{\"prompt\": $(cat examples/sdxl_txt2img_api.json)}"
```

To reach the backend from another machine, use an ssh tunnel rather than opening the port:
`ssh -L 8190:127.0.0.1:8190 gpu-host`.

### Running as a service

[`deploy/`](deploy) has a systemd user socket and service. systemd holds `127.0.0.1:8190` and
starts the backend on the first connection; the backend unloads its models after 90 s without
work and exits after 120 s with no request, so it holds no GPU memory between uses.

```bash
install -Dm755 target/release/rustyui-backend ~/.local/bin/rustyui-backend
cp deploy/rustyui-backend.socket deploy/rustyui-backend.service ~/.config/systemd/user/
# set --models and --out in the service's ExecStart, then:
systemctl --user daemon-reload && systemctl --user enable --now rustyui-backend.socket
```

After installing a new build, `systemctl --user stop rustyui-backend`: the next request starts it.

To run workflows directly from inside an existing ComfyUI install (with automatic on-demand startup
of `rustyui-backend`), see [Inside ComfyUI](#inside-comfyui).

### ComfyUI's editor without ComfyUI

ComfyUI's editor is published on PyPI as `comfyui-frontend-package`, the build ComfyUI itself
serves. `--frontend` serves it in place of rustyui's own editor; the engine answers the routes it
uses (settings, saved workflows, the queue and assets panels, the model library). Version 1.55.14
is the one checked with rustyui.

```bash
python3 -m venv ~/.local/share/rustyui/comfy-editor
~/.local/share/rustyui/comfy-editor/bin/pip install comfyui-frontend-package==1.55.14
EDITOR_DIR=$(~/.local/share/rustyui/comfy-editor/bin/python -c \
  'import comfyui_frontend_package as p, os; print(os.path.join(os.path.dirname(p.__file__), "static"))')
rustyui-backend serve --models /path/to/ComfyUI/models --out /path/to/output --frontend "$EDITOR_DIR"
```

A ComfyUI install already has the package in its Python environment; point `--frontend` at that
copy's `static` folder instead. Settings and saved workflows live in `user/default/` beside the
models folder, ComfyUI's own layout, so ComfyUI and the engine share them.

If a ComfyUI server is running on `127.0.0.1:8188`, rustyui waits for its queue to empty and asks
it to unload before each job, so the two never hold the GPU at the same time.

## Command line

```bash
rustyui-backend serve [options]                 # the API and the editor on 127.0.0.1:8190
rustyui-backend run graph.json --out DIR        # render a ComfyUI API graph once
rustyui-backend from-png picture.png --out DIR  # render the graph inside a ComfyUI or rustyui PNG
rustyui-backend compare a.png b.png             # mean and largest pixel difference, PSNR
rustyui-backend tokens "a prompt"               # the CLIP-L and CLIP-G token chunks
rustyui-backend write "an idea" --model FILE.gguf   # the prompt writer, once
rustyui-backend t2v "a prompt" [options]        # LTX-2.3 text to video (silent for now)
rustyui-backend i2v picture.png "a prompt" [options]  # LTX-2.3 image to video
```

### SDXL image options

See [Checking SDXL speed and image fidelity](docs/sdxl-validation.md) for a
comparison procedure and commands for the optional GPU tests.

`run`, `from-png` and `serve` accept the same image settings. With no flags, rustyui keeps
the usual session schedule, keeps CLIP while there is room and uses full-precision ESRGAN.
The two supported CUDA reductions use the CPU filter coefficients. Other sizes and layouts
still go through the existing resize path.

| Flag | Effect |
|---|---|
| `--phased` | For one graph with several single-pass text-to-image outputs, encode the prompts, sample the latents, then release the UNet before decoding. This delays the first image. Separate queue entries stay separate. |
| `--keep-unet` | Use the measured memory estimates for a single full-frame 1536×1536 VAE encode or decode. The normal eviction and out-of-memory retry still apply. |
| `--park-unet` | Keep one folded SDXL UNet in system RAM (about 5 GiB) and release the GPU weights for decode. CLIP is released before sampling too. The next sampler restores them. A different checkpoint or model LoRA stack replaces the copy. Classic hook loads bypass it. |
| `--pin-unet` | Like parking, with asynchronous transfers for large weights. Allows up to 5 GiB of page-locked RAM when at least 21 GiB is available. Set `RUSTYUI_NO_PIN=1` to keep the copy pageable. |
| `--independent` | Start each graph with a fresh sampling schedule. Reuse unchanged text conditioning as an ordered group. A second sampler in the same graph still sees the model on CUDA. Use this for separate prompts that should match separate launches on the same GPU. |
| `--cuda-graph` | Capture the fixed-shape part of the SDXL denoiser and replay it on later steps. Keeps up to two shapes per resident UNet. Capture has an upfront cost. Plain batched guidance and positive-only sampling can use it. ControlNet, regional conditioning, split guidance, profiling and unsupported shapes use ordinary execution. |
| `--checkpoint-prefetch N` | Ask Linux to read upcoming SDXL checkpoint blocks while the GPU loads weights. Use 1 to 8 background workers, or 0 (default) to disable. Uses the OS file cache. Try a low count on a local SSD and compare cold loads. A checkpoint already copied into the private RAM cache skips read-ahead. |
| `--checkpoint-cache-mib N` | Reserve up to N MiB of system RAM for raw SDXL checkpoint files across model changes. The default is zero. Files enter in order of use if they fit the remaining budget and leave at least 16 GiB of available host RAM. Other files stream as usual. |
| `--verify-resize` | Compare the CUDA result with the CPU output bit for bit for 4096→1536 bilinear and 6144→2048 Lanczos square reductions of a single f32 RGB image. This adds work. |
| `--fused-geglu` | **Experimental.** Combine the SDXL feed-forward projection, bias and activation. Requires the `fused-geglu` build feature. |
| `--tuned-unet` | **Experimental.** Try channels-last SDXL convolutions. Check each layer and input size against the ordinary path during warmup. |
| `--tuned-esrgan` | **Experimental.** Try a faster f32 cuDNN convolution on full and eligible partial ESRGAN tiles and combine tile blending with normalization on eligible grids. |
| `--tuned-vae` | **Experimental.** Reduce temporary memory for full-resolution SDXL encoder and decoder convolutions. |
| `--verify-vae` | Run both VAE paths for eligible layers and require bitwise agreement. This adds work and needs extra memory. |
| `--half-final` | **Approximate.** Use f16 for a terminal 4× learned upscale of one 1536×1536 image, with f32 blending. Requires one SaveImage and an unshared path, optionally through ImageScale. Can change pixels and increase peak VRAM. |

Choose one residency policy. To override the server flags for one `POST /prompt`, put
`rustyui_sdxl` in `extra_data` alongside any `extra_pnginfo`. The object replaces the
server defaults for that request. Omitted booleans are false and `unet` defaults to `auto`.
Changing only `cuda_graph` or `checkpoint_prefetch` keeps the model loaded.
Turning replay off releases the captured graphs. A new reader count takes effect at the
next checkpoint change. Any other policy change starts a clean session so cached tensors
cannot cross precision modes.

```json
{
  "extra_data": {
    "rustyui_sdxl": {
      "unet": "park",
      "independent": true
    }
  }
}
```

`unet` accepts `auto`, `keep`, `park` or `pin`. The boolean fields are `phased`, `independent`,
`cuda_graph`, `verify_resize`, `fused_geglu`, `tuned_unet`, `tuned_esrgan`, `tuned_vae`, `verify_vae` and `half_final`.
The integer `checkpoint_cache_mib` defaults to
zero in a request override and cannot exceed the server's configured limit. The integer
`checkpoint_prefetch` also defaults to zero and cannot exceed the server's `--checkpoint-prefetch`
setting. Read-ahead can increase disk contention and slow a busy system. It ends at a checkpoint switch or when the
request returns. A file that is already in the OS cache usually sees little benefit.

The fused GEGLU path targets classifier-free guidance with a batch of two
at 832×1216, 1024×1024 and 1536×1536 or matching token counts. It requires
half inputs, cuBLASLt 12.9.2 and an RTX 4090 or RTX 4070 Ti SUPER. It rounds
the projection and bias to half, uses a 128 KiB lookup table generated by
the existing device activation, then rounds the product to half. It compares
the first activation for each eligible layer and shape with the standard
path before capture. An unsupported input or a failed comparison keeps the
standard path. Warmup adds work, and a check on one input does not guarantee
bitwise equality on every checkpoint. This option leaves sampling precision,
step count and guidance unchanged.

These options are independent. On an unsupported stack, layout tuning keeps the
standard kernels.

During the initial load, `--tuned-unet` groups eligible half-precision
matrices into 64 MiB buffers. Their storage stays separate from temporary
LoRA products. The worker also lays out eligible convolution filters before
the first forward pass. It keeps the original parked weights in host RAM.
Restoring a parked stack skips matrix grouping.

The optional UNet layout targets stride-one 3×3 convolutions in SDXL residual
and upsample blocks. It requires cuDNN 9.19.0 on an RTX 4090 or RTX 4070 Ti SUPER.
It checks the first raw half-precision result for each layer and batch geometry
before reusing the layout. Each layer remembers up to eight sizes. The checks add
warmup work and use temporary GPU memory. The choices stay with the same
loaded or parked weights. Other shapes and unsupported plans use the usual
convolution. With CUDA Graphs, it prepares the usual prompt keys and values
together before the first denoiser pass so a replay can hold them without
retaining scattered temporary buffers. Warm each size before measuring it.

The optional VAE layout targets one BF16 SDXL image at 832×1216,
1024×1024 or 1536×1536 on the same two devices and cuDNN version. It writes
the last expansion and normalized features in channels-last order. It restores
the planar result while adding biases and residuals. It keeps the same spatial
extent for every convolution. Encoder blocks with a projection shortcut keep
their original layout. `--verify-vae` enables the path and also runs
the usual expansion and residual blocks for comparison. On an unsupported
device or size, both options leave the ordinary VAE in use.

For a 4× f32 ESRGAN operating on a 1024 or 1536 square input in planar
layout, the optimized blend uses the 512-pixel grid and 32-pixel overlap.
It accumulates each feathered pixel in the original tile order. The last
contributor divides by the sum of the overlapping ramps, avoiding a separate
image-sized mask and normalization pass. A lower allocation here need not
reduce the peak of the entire two-pass workflow.

The optional ESRGAN plan targets the 160-to-32 channel dense convolution in f32,
on an RTX 4090 or RTX 4070 Ti SUPER with cuDNN 9.19.0. It covers 512×512 tiles
and edges measuring 512×64 or 512×96 in either orientation. Other sizes,
channels-last images and half-precision passes use their regular paths.
The worker compares the raw convolution bit for bit on the first tile of
each eligible shape before reusing the choice with that loaded upscaler.

For a matching 4× model, the last expansion and three 3×3 convolutions can then run in 512-row
bands. Each band includes four extra rows at a shared boundary. Only its
central rows contribute to the image. The worker checks the entire raw RGB
result of the first eligible tile before switching to bands. Each check
falls back independently. These first-use comparisons cannot guarantee
identical pixels for every model and input. Leave experimental options off
when reproducing a workflow you haven't checked.

For per-request kernel timings start the server with
`RUSTYUI_PROFILE=1`. Synchronization adds overhead, so measure throughput separately.

For a series of seeds, use the same worker and keep the settings unchanged. The worker
already retains the active UNet when it fits. Changing the checkpoint or model LoRAs
discards its CUDA graphs. When the next sampler's model is known before prompt
encoding, the worker can release the previous UNet before uploading CLIP.

For independent renders, changing only the model strength on a `LoraLoader` can
reuse both encoded prompts. This applies when all prompts use one direct LoRA
chain with literal inputs. The checkpoint, adapters, CLIP strengths, texts and
encoding order must still match. A different model strength still loads the
corresponding UNet weights.

Queued prompts normally share the sampling schedule state of their checkpoint
loader. The first sampler starts with the noise schedule computed on the CPU.
Later samplers on the same loaded model compute it on CUDA, even when you edit
a LoRA strength. If a new graph replaces that checkpoint and you later return
to it, the new loader starts on the CPU again. Keeping a file in the RAM cache
does not keep the old sampler state. This distinction matters for exact pixels
because CPU and CUDA schedule calculations can round differently.

The optional checkpoint cache holds the original bytes so that
returning to a file can skip disk reads and apply the current LoRAs. For example, a
7000 MiB budget fits one 6.5 GiB checkpoint. Load the one you return to most often first.
Filling it takes time and host memory. Leave it off if you use one checkpoint or
Linux already keeps your models in its file cache. Parking a patched UNet uses
additional RAM.

To give the GPU back between renders, wait for the queue to empty and choose how
much memory to release.

* `POST /rustyui/offload` ends the GPU session and keeps the raw checkpoint cache
  in system RAM until the usual `--idle` deadline. It returns HTTP 409 if the worker
  is busy or has no cached checkpoint. Use `--checkpoint-cache-mib` at startup to
  enable caching. The next render starts a fresh session, checks the cached files
  for changes and uploads weights with the new graph's LoRAs. If its RAM budget
  is smaller than the retained copies, it starts with an empty cache.
* `POST /free` releases the GPU models, captured graphs and host checkpoint cache.
  It also works after an offload. The idle timeout releases all three automatically.

Both requests are asynchronous. Poll `GET /rustyui/status` and wait for `loaded`
to become false before measuring VRAM or queuing the next render. For a full
release, also wait for `checkpoint_cache_bytes` to reach zero. The CUDA context
can remain until server exit. Linux may still have the files in its page cache.

### Other commands

`t2v` and `i2v` take `--width` (448), `--height` (640), `--frames` (49), `--fps` (30), `--steps`
(8), `--seed` and `--out FILE.mp4`; `i2v` also takes `--strength` (1), how firmly the first frame
holds the picture, as ComfyUI's `LTXVImgToVideoInplace` holds it. The `debug-*` commands compare
rustyui's tensors with captures from ComfyUI; see [`backend/refs/`](backend/refs/README.md).

`serve` options:

| Option | Default | |
|---|---|---|
| `--listen ADDR` | `127.0.0.1:8190` | loopback addresses only; anything else is refused |
| `--models DIR` | `./models` | a folder laid out like ComfyUI's `models/`; also `RUSTYUI_MODELS` |
| `--out DIR` | `./output` | where renders go; also `RUSTYUI_OUTPUT` |
| `--prefix NAME` | `rustyui` | the `SaveImage` prefix the editor starts from |
| `--idle S` | `90` | unload the models after this long without work |
| `--exit-idle S` | `120` under socket activation, else never | exit after this long with no request |
| `--frontend DIR` | built in | serve the files in `DIR` at `/` instead of the built-in editor: a fresh `frontend/dist`, or [ComfyUI's editor](#comfyuis-editor-without-comfyui) |
| `--mirror HOST:DIR` | | copy every render to the same place under `DIR` on `HOST` (rsync over ssh, never overwriting a name already there) |
| `--writer FILE.gguf` | | enable the prompt writer with this Gemma 3 instruct model |
| `--writer-tokenizer FILE` | `text_encoders/gemma_3_12B_it_fp4_mixed.safetensors` | a safetensors file carrying Gemma 3's SentencePiece model |
| `--no-video` | | neither list nor run the video nodes, for a smaller card |

Diagnostic variables:

| Variable | Effect |
|---|---|
| `RUSTYUI_PROFILE=1` | time each kind of layer |
| `RUSTYUI_NO_FLASH=1`, `RUSTYUI_NO_LT=1` | fall back from FlashAttention and from cuBLASLt, for comparison |
| `RUSTYUI_ONE_MODEL=1` | let every other model go before each one loads, one model in VRAM at a time |
| `RUSTYUI_NO_PIN=1` | keep no page-locked copy of LTX-2.3's streamed blocks, of Gemma 3's layers or of the text projection: every upload reads the file again |
| `RUSTYUI_NO_SPREAD=1` | keep the DiT's first blocks on the card and stream the last ones, instead of spreading the ones that stay among the streamed ones, for comparison |
| `RUSTYUI_MMAP_LOAD=1` | load the image models' weights from the memory-mapped file as before (pageable copies), for comparison |
| `RUSTYUI_BATCH_CFG=1` | batch the prompt and the negative even past ComfyUI's 4x padding limit (same arithmetic, one pass) |
| `RUSTYUI_DUMP_NODES=FILE` | write every node's output tensors, for `backend/refs/cmp_nodes.py` |
| `RUSTYUI_DUMP_SAMPLER=FILE` | write the sigmas and every sampler step |

## API

ComfyUI's routes, each also under `/api/`:

| Route | |
|---|---|
| `POST /prompt` | `{"prompt", "client_id", "extra_data": {"extra_pnginfo": {...}}}`, `front`, partial execution. Answers `{"prompt_id", "number", "node_errors"}`. A graph with a broken link, a missing model file or a value out of range gets a 400, with `node_errors` naming each node and input |
| `GET /prompt`, `GET/POST /queue` | the queue; `POST /queue` clears or deletes entries |
| `GET /history[/<id>]`, `POST /history` | ComfyUI's history entries, with `outputs.<node>.images` |
| `GET /jobs[/<id>]`, `POST /jobs/<id>/cancel`, `POST /jobs/cancel` | the jobs API ComfyUI's editor uses for its queue and history |
| `POST /interrupt` | the running render stops at its next step or node, or while it waits for ComfyUI to finish. It ends in the history as an `error`, as in ComfyUI, with `cancelled: true` in `/rustyui/history` |
| `POST /free` | unload the models |
| `GET /object_info[/<Node>]` | the implemented nodes, with combos listing the installed models |
| `GET /view?filename=&subfolder=&type=` | a file from the output, input or temp folder |
| `POST /upload/image` | into the input folder |
| `GET /embeddings`, `/models[/<folder>]`, `/view_metadata/<folder>`, `/system_stats` | as ComfyUI |
| `GET /ws` | the websocket: `status`, `executing`, `progress`, `progress_state`, `executed`, `execution_*` |

The routes ComfyUI's own editor uses are answered too: `/users`, `/settings`, `/userdata`,
`/v2/userdata`, `/experiment/models`, `/extensions`, `/features` and `/internal/*`. Settings, saved
workflows and user files live in `user/default/` beside the models folder, which is ComfyUI's own
layout, so both programs open them.

rustyui's additions:

| Route | |
|---|---|
| `GET /progress` | the node running now and its sampler step |
| `GET /rustyui/status` | the queue, the running node and step, whether a prompt writer is loaded |
| `GET /rustyui/history[/<id>]` | every prompt run, from any client, with its outputs (and with `<id>`, its graph). Kept across restarts in `$XDG_STATE_HOME/rustyui/history.json` |
| `POST /rustyui/cancel` | `{"ids": [...]}`: stop or unqueue each prompt, whichever it needs |
| `POST /rustyui/history/forget` | `{"ids": [...]}`: take entries off that list; the files stay |
| `GET /rustyui/thumb?filename=&subfolder=&w=320` | a small copy of an output, 32 to 1024 px wide |
| `POST /rustyui/write` | `{"idea", "prompt"}` → `{"prompt", "tokens", "seconds"}`, when `--writer` is set |
| `POST /rustyui/offload` | end the GPU session and keep the raw checkpoint cache in system RAM until `--idle` |

Each entry of `extra_data.extra_pnginfo` is written as a PNG text chunk, as ComfyUI does (JSON
ASCII-escaped, since PNG text is Latin-1). Model names, `filename_prefix` and `/view` paths are kept
inside their folders, symlinks followed.

## The editor

It is served at `/`, and its old address `/simple/` redirects there. See
[`frontend/README.md`](frontend/README.md).

**`/`: the form.** Stable Diffusion WebUI Forge's layout, for SDXL: the checkpoint on top, txt2img,
img2img and PNG Info tabs, the hires fix, an upscale after the last decode, a LoRA list that inserts
`<lora:name:weight>` tags, and the prompt writer when one is loaded. Each run is a ComfyUI API graph
built from the nodes above, so every picture it makes reopens in ComfyUI. PNG Info reads both
ComfyUI graphs and A1111/Forge `parameters` text.

**`/#graph`: the node graph.** A LiteGraph node editor with a queue, a history with thumbnails, and
a picture viewer. It reads the backend's nodes from `/object_info`, so it offers only what rustyui
runs, with the installed models in each combo. Undo and redo cover every edit and every graph you
open. **Stop** ends the prompt that is rendering, and **Remove** takes a waiting one off the queue. A
node that a check or a render fails in is outlined in red.

In both views only what an output node needs is run, in ComfyUI's order, after the graph is checked.

## How it matches ComfyUI

<img src="docs/same-graph.jpg" alt="the lighthouse graph rendered by ComfyUI and by rustyui, and their difference" />

The lighthouse graph (1216x832, dpmpp_2m karras, 30 steps) rendered by ComfyUI's server and by
rustyui on an RTX 4090: the same picture, all 1,011,712 pixels (`rustyui-backend compare`). The
third panel is their difference, amplified eight times. Every stage on the way matches too, tensor
for tensor: both text encoders, each UNet block, the sigmas and every sampler step, and the VAE
decode, each checked against a capture from ComfyUI ([`backend/refs/`](backend/refs/README.md)).

<img src="docs/same-graph-hires.jpg" alt="the same graph with a hires fix, in ComfyUI and in rustyui, and their difference" />

With the hires fix ([`lighthouse-hires.json`](docs/examples/lighthouse-hires.json)) at 1824x1248,
identical too (all 6,829,056 values), and so is every node on the way: the ESRGAN x4 upscale, the
lanczos resize, the VAE encode, the second KSampler at denoise 0.4 and its decode. The same holds
with two LoRAs (one f32 file patching both text encoders and the UNet, one bf16 file under
diffusers' names), and with euler_ancestral or euler on the normal schedule.

**The reference.** The goal is ComfyUI's output, not output close to it. The checks run against
ComfyUI as its server runs: torch 2.11 for CUDA 13.0, cuDNN 9.19, DynamicVRAM model patching and
comfy_kitchen's CUDA kernels. Some results depend on the hardware, as they do in PyTorch (the CUDA
noise layout on the GPU's SM count, cuDNN's engine choice on the GPU, x264's slicing on the CPU
count), so exactness holds against ComfyUI on the same machine. The example pictures above were
checked on an RTX 4090 against ComfyUI 0.39.0 (torch 2.11.0+cu130, cuDNN 9.19, comfy_kitchen
0.2.37, comfy-aimdo 0.5.6) started with default flags, so DynamicVRAM was on.

Which ComfyUI setup that is matters. ComfyUI started with `--disable-dynamic-vram` patches LoRAs into
the weights another way, and on SDXL graphs with LoRAs its pictures differ from its own default-flag
pictures (same composition, fine detail moved; each setup repeats itself exactly). rustyui matches the
default, DynamicVRAM setup; against a ComfyUI run with `--disable-dynamic-vram`, expect the same
differences ComfyUI shows between its two setups.

A graph with several samplers can also give ComfyUI a different first picture from one start to the
next. ComfyUI runs a graph's independent output nodes in the order of a Python set of their ids,
which changes with every start (string hashes are randomized per process), and the `normal` and
`sgm_uniform` schedules take their sigmas on the CPU until a model has sampled and on the card after,
an ulp apart at some steps. So on a cold start, the first sampler on one of those schedules matches
ComfyUI's picture when ComfyUI happens to run it first as well (rustyui runs output nodes in the same
order at every start); every later run on a server matches either way (2026-12-03). `dev/check.py`
starts ComfyUI with `PYTHONHASHSEED=0`, so its order repeats from one check to the next, and counts
a cold run that differs only through this order apart from real differences.

| Piece | How rustyui runs it |
|---|---|
| Seeds | The starting latent is PyTorch's CPU `randn` (MT19937 and the AVX2 Box-Muller over blocks of 16), bit-identical, with a latent's `batch_index` drawn one latent at a time as `prepare_noise` draws it. Ancestral noise is PyTorch's CUDA `randn`, drawn by cuRAND's own device code in torch's launch layout. `dpmpp_2m_sde` uses torchsde's Brownian tree as ComfyUI builds it |
| Prompts | ComfyUI's tokenizer rules: weights against the empty prompt, `embedding:name` only after whitespace, 77-token chunks that never split a short group, CLIP-L padded with EOS and CLIP-G with 0 |
| Text encoders | f16 weights, f32 maths on torch's kernels, the penultimate layer without the final norm, G's projected EOS state as the pooled vector |
| UNet | f16, with torch's GroupNorm, LayerNorm and SiLU, cuDNN convolutions planned as torch plans them, FlashAttention-2 |
| LoRA | folded as ComfyUI's server folds them: in the compute dtype, each `up @ down` on torch's GEMM, scaled and rounded LoRA by LoRA in order. Nodes run in ComfyUI's execution order, which this depends on |
| Schedules | ComfyUI's sigma table and schedules, bit for bit at every step count from 1 to 300, using torch's CPU kernels: an FMA linspace, Sleef's `powf` for karras, and Intel MKL's `exp` and `log`, which torch itself links. `beta` matches scipy's `beta.ppf` for 1 to 1000 steps |
| Upscaling | ESRGAN in f32 on torch's convolutions, tiled and feathered as ComfyUI tiles, NHWC or NCHW memory as torch would have it; lanczos ported from Pillow's `Resample.c`; bilinear as `F.interpolate` |
| VAE | bf16 decode, attention on torch's memory-efficient kernel, pixels as `trunc(255 * clamp((x + 1) / 2, 0, 1))`; the tiled nodes' feathered tiles summed and divided in f32 in `tiled_scale`'s order, as ComfyUI does on the CPU |
| ControlNet, preprocessors | the hint encoder and union merge in f16; Canny as kornia runs it; Depth Anything V2 as comfyui_controlnet_aux runs it, with OpenCV's resizes ported or called through IPP |
| SAM 3 | as ComfyUI-RMBG runs it under torch's bf16 autocast, including its TF32 feed-forward and the decoder's explicit attention GEMMs |
| Impact's detailer | the pack's CPU steps (oneDNN's blur, OpenCV's contours, Pillow's LANCZOS) reproduced, then KSampler with Impact's differences |
| TiledAttentionCouple | the pack's cross-attention patch, block by block, and Python's `random` for the shuffle |

Where the reference ComfyUI has no copy of a node pack (comfyui_controlnet_aux, ComfyUI-RMBG,
ComfyUI-Impact-Pack), the node is checked stage by stage against the pack's own code loaded into
ComfyUI's Python, and whole graphs against the PNG ComfyUI makes with the pack loaded.

**LTX-2.3.** Every piece of the video pipeline reproduces ComfyUI's tensors exactly: fp8 linears as
torch's `scaled_mm` (or dequantized to bf16 where the file asks for full precision), attention as torch's SDPA picks it (FlashAttention-2, or cuDNN's graph for a
masked attention, built as torch builds it), comfy_kitchen's fused kernels compiled from their own
source, Gemma 3 in f32 on the full padded sequence (its attention on torch's memory-efficient
kernel, built from torch's source), the text projection and connectors, the 48-block DiT, the
samplers, image-to-video conditioning, guides, LoRAs folded as DynamicVRAM folds them, the
streaming video VAE, the latent upscalers, and the audio VAE and vocoder. A three-pass
image-to-video workflow (five LoRAs, a guide, both latent upscalers, sound) gives ComfyUI's MP4 to
the byte: every frame, every H.264 and AAC packet, and on the way every node's output. So does a
guide at CFG above 1, with `CFGGuider` or `LTXVDualCFGGuider` (the negative and the prompt as one
batch through the guide-masked attention, as ComfyUI's server runs them).

## Performance

Measured on 2026-12-03 on an RTX 4090 (24 GB), rustyui at commit 40082ba against ComfyUI 0.39.0
(torch 2.11.0+cu130) with default flags, by [`dev/check.py`](dev/check.py): the same graph, seed and
files in both, and the same output from both (every picture, frame and sound sample compared: all
identical). Each figure is the median of three runs; "from process start" means starting the engine
and waiting for the finished file, with the model files already in the page cache. The desktop held
about 3.4 GB of the card, for both engines alike. Other hardware and versions will differ.

| SDXL graph | | ComfyUI | rustyui |
|---|---|---|---|
| [`lighthouse.png`](docs/examples/lighthouse.png), 1216x832, 30 steps | from process start | 9.8 s | 4.1 s |
| | warm, new seed | 3.27 s | 2.88 s |
| | the 30 sampling steps | 2.89 s | 2.69 s |
| two LoRAs, 1024x1792, 30 steps | from process start | 13.2 s | 6.6 s |
| | warm, new seed | 5.81 s | 5.17 s |
| | the 30 sampling steps | 5.17 s | 4.84 s |
| [`lighthouse-hires.json`](docs/examples/lighthouse-hires.json), to 1824x1248 | from process start | 16.4 s | 10.7 s |
| | warm, new seed | 9.30 s | 8.50 s |
| | the sampling steps of both passes | 6.11 s | 5.72 s |

| Anima, 1024x1024, 30 steps (`anima-base-v1.0`) | ComfyUI | rustyui |
|---|---|---|
| from process start | 13.5 s | 8.0 s |
| warm, new seed | 6.62 s | 6.69 s |
| the 30 sampling steps | 6.36 s | 6.39 s |

How quickly each engine lets the card go, measured on 2026-11-12 on the same card against the same
ComfyUI (median of three runs, every image identical to ComfyUI's). The last column says which rustyui
build each row comes from: fa472d4 is the code in this repository; 20ab388 is the build just before it,
which loads and frees the models the same way but paused between small uploads.

| SDXL graph | | ComfyUI | rustyui | rustyui build |
|---|---|---|---|---|
| lighthouse, 1216x832 | VRAM held after the job | 7155 MiB | 7207 MiB | 20ab388 |
| | `POST /free` to under 1 GiB above idle | 0.16 s | 0.16 s | 20ab388 |
| two LoRAs, 1024x1792 | VRAM held after the job | 7157 MiB | 8232 MiB | fa472d4 |
| | `POST /free` to under 1 GiB above idle | 0.16 s | 0.15 s | fa472d4 |
| lighthouse-hires, to 1824x1248 | VRAM held after the job | 7253 MiB | 7922 MiB | 20ab388 |
| | `POST /free` to under 1 GiB above idle | 0.15 s | 0.17 s | 20ab388 |

"VRAM held" counts freed memory the allocator keeps for the next job, so it depends on the build: on the
two-LoRA graph 20ab388 held 7463 MiB and fa472d4 holds 8232 MiB, so expect the fa472d4 figure for the
other two graphs to be somewhat higher than shown. The free times do not depend on it. After a free each
engine keeps its CUDA context, about 530 MiB for ComfyUI and 470 MiB for rustyui, until the process ends.

Before these changes rustyui took 0.44 s to get under 1 GiB: it unmapped the checkpoint (about 0.25 s for
6.6 GiB of read pages) before the first model left the card. It also held about 0.6 GB more, with three
copies of each of CLIP-G's fused attention projections. On the two-LoRA graph the UNet with its LoRAs now
loads in 0.72 s (0.95 s before) and a cold run takes 8.8 s from process start (9.0 s before).

From a cold start rustyui is done in about 40 to 65 percent of ComfyUI's time: the server answers in
0.2 s against about 5 s, and its GPU kernels come from a compile cache kept in its own cache folder.
Warm, with the models already loaded, an SDXL run takes 88 to 91 percent of ComfyUI's time and the
sampling steps themselves 93 to 94 percent. The matrix products, convolutions and attention are the
same kernels in both and take the same time; rustyui spends less on the small passes between them
(adds, norms, the copies between feature maps and tokens), waits less between kernels, and computes
each cross-attention's projection of the prompt once for a sampler run where ComfyUI computes it at
every step. Anima's steps take the same time in both (rustyui 0.5 percent slower). When the work
stops, rustyui lets the card go: it unloads its models after 90 s without work and exits after 120 s
with no request, where ComfyUI keeps its models (7.1 GB for SDXL) until it is stopped.

LTX-2.3 with the published 42 GB bf16 DiT listed under [Supported models](#supported-models) does not
fit on a 24 GB card, so rustyui keeps as many of its 48 blocks on the card as leave room for the work
(21 here) and streams the rest every step from page-locked memory, one block ahead, the blocks that
stay spread evenly among the streamed ones so that each upload overlaps the blocks before it. Gemma 3's
layers and the text projection (8.9 GB) stay in page-locked RAM between prompts too, so a new prompt
is encoded in 0.65 s whatever the page cache holds. On the [video example](#examples) (640x448, 153
frames, 8 steps), with all 9 videos from each file identical to ComfyUI's in every frame and sound
sample:

| LTX-2.3 image to video | ComfyUI, bf16 DiT | rustyui, bf16 DiT | ComfyUI, fp8 DiT | rustyui, fp8 DiT |
|---|---|---|---|---|
| from process start | 32.2 s | 21.7 s | 27.6 s | 15.6 s |
| warm, new seed | 12.5 s | 11.5 s | 10.1 s | 9.1 s |
| warm, new prompt | 14.0 s | 13.0 s | 11.7 s | 10.6 s |
| the 8 sampling steps | 8.98 s | 9.46 s | 6.91 s | 7.14 s |

With a LoRA on the bf16 DiT (strength 0.8, 1.3 GB), on the same example and setup, every video
again identical:

| LTX-2.3 image to video, with a LoRA | ComfyUI | rustyui |
|---|---|---|
| from process start | 40.9 s | 33.9 s |
| warm, new seed | 16.7 s | 11.9 s |
| warm, new prompt | 17.8 s | 13.6 s |
| the 8 sampling steps | 9.80 s | 9.47 s |

rustyui folds the LoRA into each layer once and keeps the folded layers in page-locked RAM, so a
streamed block uploads as fast with a LoRA as without. Without LoRAs, the sampling steps are the one
row where rustyui is behind, by 3 to 5 percent. ComfyUI 0.39 replays
each DiT block as a captured CUDA graph (its "model compiler"); rustyui launches every kernel each
step. The video decode and a new prompt let only as many of the DiT's blocks leave the card as they
need, and the next sampling brings those back.

An earlier measurement on an RTX 4070 Ti SUPER had the two-LoRA graph at 15.0 s for rustyui against
41.6 s for ComfyUI. It has not been repeated with the setup above, so it is left out.

rustyui runs the kernels PyTorch runs, which is what keeps the rounding identical:
FlashAttention-2 (trimmed, built with torch's flags and split-KV heuristic), cuDNN convolutions
planned as torch plans them, cuBLASLt linears with the bias in the epilogue, and fused
group-norm/SiLU, layer-norm and GEGLU kernels written to PyTorch's arithmetic
(`backend/kernels/ops.cu`). It also keeps a node's outputs while nothing upstream changes, keeps the
DiT and the text context loaded between graphs until another model needs the room, and uploads
weights through page-locked memory.

## Network access

The backend answers its own machine only. It refuses to listen anywhere but loopback (a socket
passed by systemd included), and refuses a request whose `Host` is not a loopback name (DNS
rebinding), whose `Origin` is not the editor's own (another local port included), or that the
browser marks as cross-site (`Sec-Fetch-Site`). Opening the editor from a link, a top-level
navigation to `/` (or its old address `/simple/`), is the one cross-site request let through.
Scripts and `curl` send none of these headers and work as they do with ComfyUI. From another
machine, use an ssh tunnel.

## Architecture

```
rustyui/
├── backend/                 rustyui-backend: the server and the renderer
│   ├── src/
│   │   ├── main.rs            the command line
│   │   ├── server*.rs         the HTTP API, websocket, queue, jobs, files and user data
│   │   ├── validate.rs        checks a graph before it is queued
│   │   ├── graph*.rs          runs a ComfyUI API graph node by node, caching models and outputs
│   │   ├── model.rs, sdxl.rs  checkpoint and LoRA loading, SDXL's memory and speed settings
│   │   ├── clip.rs, prompt.rs, tokenizer.rs   SDXL's text encoders and ComfyUI's prompt rules
│   │   ├── unet.rs, vae.rs    the SDXL UNet and VAE
│   │   ├── sampling.rs, brownian.rs, torchcpu.rs, rng.rs   schedules, samplers and torch's RNGs
│   │   ├── controlnet.rs, canny.rs, depth_anything.rs, sam3.rs, impact.rs
│   │   ├── upscale.rs, resample.rs, rife.rs   ESRGAN, Pillow-exact resizes, frame interpolation
│   │   ├── ltx*.rs, gemma.rs  LTX-2.3: the DiT, video and audio VAEs, upscalers, Gemma 3
│   │   ├── anima*.rs, qwen3.rs, wan_vae.rs    Anima (in progress)
│   │   ├── kernels.rs, nn.rs  custom kernels, cuDNN and cuBLASLt calls
│   │   └── writer.rs          the optional prompt writer
│   ├── kernels/             ops.cu (fused kernels), conv.cpp and sdpa.cpp (cuDNN graphs),
│   │                        mem_eff.cu (torch's memory-efficient attention), ck.cu (comfy_kitchen)
│   ├── assets/              ComfyUI's node definitions, tokenizer data
│   └── refs/                capture scripts that record ComfyUI's tensors to check against
├── frontend/                rustyui's editor, served at /
├── comfyui-rustyui/         the ComfyUI node pack ("Run on rustyui")
├── third_party/             patched candle crates and vendored native dependencies
├── deploy/                  systemd user socket and service
├── dev/                     the pinned Docker / Podman build container
├── scripts/                 host dependency installer (Intel MKL and IPP ICV)
├── docs/                    pictures and example outputs
└── examples/                ComfyUI API graphs
```

`third_party/` holds patched **candle-core** (f32 accumulation in half-precision cuDNN
convolutions, as PyTorch's; a clearable CUDA parameter cache) and **candle-flash-attn** (trimmed,
built with PyTorch's flags, plus the split-KV kernels SDPA picks for short queries), the
cudnn-frontend, CUTLASS and memory-efficient-attention headers torch 2.11 builds with, and the
download instructions for Intel MKL, Intel IPP ICV and PyAV's FFmpeg.

## Limitations and roadmap

- Linux and NVIDIA only, built and tested on compute capability 8.9.
- Image models: SDXL and Anima. No SD 1.5, SD3, Flux or other families yet.
- Only the nodes listed above. There is no Python host: custom nodes are ported to Rust one at a
  time, each as its pack defines it, and a graph with a node not ported yet is refused, with the
  node's name.
- LTX-2.3: `LTXVAddGuide` takes one picture, not a guide video; `t2v` from the command line is
  silent; the fp8 DiT with LoRAs runs but does not match ComfyUI, whose own output for it changes
  from one start to the next (see [Supported models](#supported-models); the bf16 DiT matches).
- Exactness is checked against one reference setup (above). On other GPUs, CPUs or library
  versions the numbers can differ, as ComfyUI's own would.
- ComfyUI subgraphs open in the node graph as red nodes. A graph with subgraphs needs ComfyUI's
  editor, through [the node pack](#inside-comfyui) or [on its own](#comfyuis-editor-without-comfyui).

Next:

- [ ] Anima: LoRAs on the text encoder, and `VAEEncode` with the Wan VAE (img2img and inpainting)
- [ ] more of ComfyUI's core nodes and of the common node packs, each checked against ComfyUI
      ([#12](https://github.com/gabeparra/rustyui/issues/12))
- [ ] LTX-2.3: the fp8 DiT with LoRAs matching a repeatable ComfyUI setup
      ([#8](https://github.com/gabeparra/rustyui/issues/8))
- [ ] LTX-2.3: the DiT blocks that stay on the card replayed as CUDA graphs, as ComfyUI 0.39 does,
      for the last few percent of its sampling steps
- [ ] where a pack makes ComfyUI faster (SageAttention and the like), the same natively, with
      ComfyUI's results

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup and the checks a change should
pass, and [SECURITY.md](SECURITY.md) for reporting a security problem.

Bug reports are most useful with the API graph that shows the problem (any PNG made by rustyui or
ComfyUI carries it) and, for a difference from ComfyUI, the ComfyUI and torch versions it was
compared with.

A new node keeps ComfyUI's class name, inputs, widget order, defaults and outputs, takes its
definition from ComfyUI's `/object_info` (`backend/refs/object_info_ref.py`), and comes with a check
against a capture from ComfyUI, as the scripts in [`backend/refs/`](backend/refs/README.md) do, or a
graph that [`dev/check.py`](dev/check.py) renders in both engines with every value equal.
Run `cargo test --release -p rustyui-backend`, the editor's tests (`cd frontend && bun test`) and
the node pack's (`python3 -m unittest discover -s comfyui-rustyui/tests`) before sending a change.

## Models

No model weights are included or downloaded by rustyui. Checkpoints, LoRAs, upscalers, text
encoders and the other files come from their authors, each under its own license and terms, and you
are responsible for the ones you download and use. The example graphs and pictures name public
models (SDXL base, Juggernaut XL v9, Remacri) only as examples.

## Relationship to ComfyUI

rustyui is an independent project. It is not affiliated with or endorsed by Comfy-Org or the
ComfyUI project. It implements ComfyUI's HTTP API and file formats for compatibility and ports
parts of ComfyUI's code to Rust (credited in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). It
includes no copy of ComfyUI or of its editor: the node pack runs inside your own ComfyUI, and
ComfyUI's editor comes from Comfy-Org's own package.

## License

rustyui is licensed under the [GNU General Public License v3.0](LICENSE), the license of ComfyUI,
from which several parts are ported. The vendored code in `third_party/` and `backend/kernels/ck.cu`
keeps its own licence (Apache-2.0, MIT or BSD-3-Clause); see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Intel MKL and Intel IPP ICV are under Intel's own licences. They are not part of this repository:
you download them yourself, and the build links them statically. A binary built with them carries
Intel's code, so do not redistribute such binaries unless Intel's terms allow it.
