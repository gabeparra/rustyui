# Checking SDXL speed and image fidelity

Use a dedicated GPU and the same checkpoint, VAE, LoRAs, prompts, sampler, dimensions
and seeds in each engine. A change in LoRA order, guidance, precision or sampling
schedule can change the image. Compare images on the same GPU with the same driver
and libraries. Keep the original reference when you try another memory policy.

## Build and test

Follow the [build instructions](../README.md#building). The default build supports
CUDA Graphs and the memory policies. The optional
[precompiled kernels](../README.md#precompile-sdxl-kernels) require additional tools.

```bash
cargo fmt -p rustyui-backend --check
cargo clippy --release --locked -p rustyui-backend --no-deps -- -D warnings
cargo test --release --locked -p rustyui-backend
```

On an idle CUDA device, run the ignored SDXL tests serially. The second invocation
also tests the optional fused projection and requires its build dependencies.

```bash
cargo test --release --locked -p rustyui-backend -- sdxl_cuda_ --ignored --test-threads=1
cargo test --release --locked -p rustyui-backend --features fused-geglu -- sdxl_cuda_ --ignored --test-threads=1
```

## Compare a workflow

1. Copy an [example graph](../examples/README.md) and point its loaders at your
   own models. Use the API graph format. Save the reference PNG in ComfyUI.
2. Run the same graph on rustyui. Keep a separate output directory for each
   configuration. If you use the server, isolate it from any live ComfyUI instance.
   The backend can ask the local ComfyUI process to unload its models.
3. Compare decoded RGB values. A lossless run has mean and maximum absolute
   differences of zero and infinite PSNR. PNG metadata and compression can differ.
4. Turn on one [SDXL option](../README.md#sdxl-image-options) at a time.
   Repeat with the options combined. Leave `--half-final` off for exact work.
   Use `--verify-vae` and `--verify-resize` for separate diagnostic runs.

```bash
rustyui-backend run graph.json --out baseline
rustyui-backend run graph.json --out tuned --cuda-graph --tuned-unet --tuned-vae --tuned-esrgan
rustyui-backend compare reference.png path-to-baseline.png
rustyui-backend compare reference.png path-to-tuned.png
```

For coverage beyond the examples, include a single pass with two LoRAs and a
two-pass graph using 1024, 1536 and 2048 pixel square images. Exercise the
4× upscaler before the second pass and again at the end. Check the whole image,
including the partial tiles and overlap seams. A fallback can preserve the output
without exercising the intended kernel. Check the log and the CUDA tests too.

## Measure a queue

Use one long-lived worker for each configuration. Track time to the first PNG
separately from later seeds. Record the time until each image is available,
peak process VRAM including startup and peak resident system memory. Reverse
launch order for a second round. Compare corresponding seeds in both rounds.

* Change the text, then just the model LoRA strength. Check that unchanged
  conditioning is reused only for supported graphs.
* Switch checkpoints and switch back. For separate launches, compare against
  `--independent`. For a session, keep the same prompt ordering in both engines.
* Compare `--keep-unet`, `--park-unet` and `--pin-unet` separately. Measure RAM
  alongside VRAM. Pinning can reduce transfer time while tying up physical RAM.
* For `--phased`, use one graph with several eligible single-pass outputs.
  Include the delay until the first image as well as the total time.
* With a configured raw checkpoint cache, test `POST /rustyui/offload` and
  `POST /free` separately after the queue drains. Wait for the state reported
  by `GET /rustyui/status` before sampling memory or starting a new request.

Keep diagnostic comparisons, profiling and normal timing in separate runs.
Repeat the checks when changing models or the CUDA, cuDNN or driver versions.
