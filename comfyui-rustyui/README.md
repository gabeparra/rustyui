# rustyui for ComfyUI

A ComfyUI custom node that runs a whole workflow on
[rustyui-backend](https://github.com/gabeparra/rustyui) instead of ComfyUI's own executor. You
keep ComfyUI's editor, your saved workflows and your models folder; the rendering happens in
rustyui, which gives the same pixels for the graphs it supports, often faster.

It is one node, **Run on rustyui** (category `rustyui`). Add it anywhere in a workflow and queue
as usual. Turn its `enabled` switch off, or bypass it, and the workflow runs in ComfyUI again.

## What you need

- ComfyUI (tested with 0.39.0).
- A built `rustyui-backend` binary on the same machine, built as the
  [main README](https://github.com/gabeparra/rustyui#installing) describes, and findable by the
  node pack (see below). The node talks to it over HTTP on `127.0.0.1:8190` by default;
  `rustyui-backend` only answers its own machine.
- Nothing else: the node pack uses only Python's standard library and ComfyUI itself.

## Install

Build `rustyui-backend` first (see the [main README](https://github.com/gabeparra/rustyui#installing)).
Then link or copy `comfyui-rustyui/` into ComfyUI's `custom_nodes/`, and restart ComfyUI:

```bash
git clone https://github.com/gabeparra/rustyui.git ~/rustyui
ln -s ~/rustyui/comfyui-rustyui /path/to/ComfyUI/custom_nodes/comfyui-rustyui
```

Restart ComfyUI and add **Run on rustyui** to a workflow. You do not need to start
`rustyui-backend` by hand: when you queue and nothing is answering at a loopback URL (`127.0.0.1`,
`localhost`, or `[::1]`), the node pack starts `rustyui-backend` itself with ComfyUI's own
`models/` and `output/` folders and `--idle 90 --exit-idle 120`, so it unloads its models after
90 s idle and exits after 120 s idle to free the GPU.

The node pack looks for the `rustyui-backend` binary in this order:

1. `RUSTYUI_BACKEND` in ComfyUI's environment
2. `rustyui-backend` on `PATH`
3. `~/.local/bin/rustyui-backend`
4. `target/release/rustyui-backend` and `target-dev/release/rustyui-backend` in the rustyui
   checkout, when `comfyui-rustyui` is symlinked from that checkout

A link follows `git pull` and lets the pack find a build inside the checkout; a copy (`cp -r`)
stays as it is and needs the binary on `PATH`, in `~/.local/bin/rustyui-backend`, or named by
`RUSTYUI_BACKEND`. ComfyUI's log says `[rustyui]` when a workflow is sent or the backend is
started.

Running `rustyui-backend` under systemd socket activation (`deploy/` in the repository) or
starting it yourself is optional: if a backend is already answering at the node's URL, the node
pack uses it and does not start a second copy.

## Use

1. Open a workflow in ComfyUI. Add **Run on rustyui** (double-click the canvas, type "rustyui").
2. Queue. The node's `url` says where the backend listens (`RUSTYUI_URL` in ComfyUI's environment
   changes the default, `http://127.0.0.1:8190`). For loopback URLs, the pack starts the backend
   if it is not already answering.
3. The pictures or video show on the Run on rustyui node, and in ComfyUI's queue and assets.

What happens on Queue: ComfyUI hands the workflow to the node pack before it runs anything. The
pack unloads ComfyUI's own models so the two programs do not hold the card at once, starts
`rustyui-backend` on demand if nothing is answering at a loopback URL, sends the graph (without
the Run on rustyui node), waits, and copies back what rustyui made. ComfyUI's progress bar follows
rustyui's sampler steps, and ComfyUI's Interrupt cancels the render in rustyui too.

The saved PNGs carry the workflow, as ComfyUI's do, so a picture dropped on ComfyUI reopens it.

## Limits

- rustyui runs the nodes its README lists under
  [Supported nodes](https://github.com/gabeparra/rustyui#supported-nodes) (SDXL, LTX-2.3 and a set
  of custom-node ports). A workflow with any other node is refused before it starts, and the
  error names the node: turn the switch off to run that workflow in ComfyUI.
- PreviewImage runs in rustyui, and its pictures show on the node from ComfyUI's temp folder, as
  ComfyUI's own previews do. Other preview nodes are not ported; use SaveImage or SaveVideo.
- The whole workflow runs in one place. Mixing ComfyUI nodes and rustyui nodes in one run is not
  possible: the two programs do not share tensors.
- "Queue selected output nodes" runs every output node of the workflow.
- Like ComfyUI, the node does not run again when nothing in the workflow changed; change a seed
  or a widget to render again.

## Tests

```bash
python3 -m unittest discover -s comfyui-rustyui/tests
```

They run against a stand-in for the backend and need neither ComfyUI nor a GPU.

## License

GPL-3.0, as the rest of rustyui.
