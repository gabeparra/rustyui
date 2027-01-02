#!/usr/bin/env bash
# Run a command in rustyui's dev container (the image tag.sh names; dev/build-image.sh builds it),
# as your user, with the GPU:
#   dev/run.sh sh -c 'cd frontend && bun install --frozen-lockfile && bun run build'
#   dev/run.sh cargo build --release
#   dev/run.sh cargo test --release -p rustyui-backend
#   dev/run.sh                      (a shell)
# Uses Docker when available and reachable, otherwise Podman; set CONTAINER_ENGINE=docker|podman
# to choose explicitly. Set RUSTYUI_DEV_GPU=0 to run without GPU passthrough (for example, to
# build or run unit tests on a CPU-only machine).
#
# The repository is mounted where it is on the host and builds go to target-dev/, so the host's
# own target/ stays as it is. A ComfyUI install (COMFYUI_DIR, default ~/ComfyUI) has its models
# mounted read-only and its input and output folders writable; RUSTYUI_MODELS overrides the models
# folder, and existing --models/--out directories passed in the command are also mounted.
# RUSTYUI_DEV_MOUNTS adds more read-only folders (space-separated), for example where model
# symlinks point. The network is the host's: a backend started here listens on the host's loopback
# like an installed one, so give it another --listen port while another copy runs.
set -euo pipefail

DIR=$(cd "$(dirname "$0")" && pwd -L)
REPO=$(cd "$DIR/.." && pwd -L)
IMAGE=${RUSTYUI_DEV_IMAGE:-localhost/rustyui-dev:$("$DIR/tag.sh")}
H=$HOME
CHOME="/home/$(id -un)"
C=${COMFYUI_DIR:-$H/ComfyUI}
MODELS=${RUSTYUI_MODELS:-$C/models}

pick_engine() {
  if [ -n "${CONTAINER_ENGINE:-}" ]; then
    printf '%s\n' "$CONTAINER_ENGINE"
    return
  fi
  if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
    printf 'docker\n'
  elif command -v podman >/dev/null 2>&1; then
    printf 'podman\n'
  elif command -v docker >/dev/null 2>&1; then
    printf 'docker\n'
  else
    echo "Neither docker nor podman was found on PATH." >&2
    exit 1
  fi
}

ENGINE=$(pick_engine)
IS_PODMAN=0
if [ "$(basename "$ENGINE")" = "podman" ] || "$ENGINE" --version 2>/dev/null | grep -qi podman; then
  IS_PODMAN=1
fi

if [ $# -eq 0 ]; then
  set -- bash
fi

mkdir -p "$H/.cache/rustyui"

declare -A MOUNTED=()
MOUNT_ARGS=()

add_mount() {
  local dir=$1
  local mode=${2:-rw}
  [ -d "$dir" ] || return 0
  local logical
  logical=$(cd "$dir" && pwd -L)
  # Skip anything already mounted or inside an already-mounted repo
  if [ -n "${MOUNTED[$logical]+x}" ]; then
    return 0
  fi
  if [ "$logical" = "$REPO" ] || [[ "$logical" == "$REPO/"* ]]; then
    if [ -n "${MOUNTED[$REPO]+x}" ]; then
      return 0
    fi
  fi
  MOUNTED[$logical]=1
  if [ "$mode" = "ro" ]; then
    MOUNT_ARGS+=(-v "$logical:$logical:ro")
  else
    MOUNT_ARGS+=(-v "$logical:$logical")
  fi
}

add_mount "$REPO" rw
add_mount "$MODELS" ro
add_mount "$C/input" rw
add_mount "$C/output" rw

if [ -n "${RUSTYUI_DEV_MOUNTS:-}" ]; then
  read -r -a EXTRA_MOUNTS <<< "$RUSTYUI_DEV_MOUNTS"
  for d in "${EXTRA_MOUNTS[@]}"; do
    add_mount "$d" ro
  done
fi
# RIFE's checkpoints live in their node's folder
add_mount "$C/custom_nodes/ComfyUI-Frame-Interpolation/ckpts" ro

# Also mount any existing host directories passed directly via --models or --out
ARGS=("$@")
for ((i = 0; i < ${#ARGS[@]}; i++)); do
  arg=${ARGS[$i]}
  case "$arg" in
    --models)
      if ((i + 1 < ${#ARGS[@]})); then
        add_mount "${ARGS[$((i + 1))]}" ro
      fi
      ;;
    --models=*)
      add_mount "${arg#--models=}" ro
      ;;
    --out)
      if ((i + 1 < ${#ARGS[@]})); then
        add_mount "${ARGS[$((i + 1))]}" rw
      fi
      ;;
    --out=*)
      add_mount "${arg#--out=}" rw
      ;;
  esac
done

RUN_ARGS=(run --rm -i)
if [ -t 0 ]; then
  RUN_ARGS+=(-t)
fi

if [ "$IS_PODMAN" -eq 1 ]; then
  RUN_ARGS+=(--userns=keep-id --security-opt label=disable)
  if [ "${RUSTYUI_DEV_GPU:-1}" != "0" ]; then
    RUN_ARGS+=(--device nvidia.com/gpu=all)
  fi
else
  RUN_ARGS+=(--user "$(id -u):$(id -g)" -e "HOME=$CHOME")
  if [ "${RUSTYUI_DEV_GPU:-1}" != "0" ]; then
    RUN_ARGS+=(--gpus all)
  fi
fi

RUN_ARGS+=(
  --network host
  -e "CARGO_TARGET_DIR=$REPO/target-dev"
  -e "RUSTYUI_MODELS=$MODELS"
  -v "$H/.cache/rustyui:$CHOME/.cache/rustyui"
  -v "rustyui-dev-cargo-registry:$CHOME/.cargo/registry"
  -v "rustyui-dev-cargo-git:$CHOME/.cargo/git"
  -v "rustyui-dev-cudaforge:$CHOME/.cudaforge"
  "${MOUNT_ARGS[@]}"
  -w "$REPO"
  "$IMAGE"
)

exec "$ENGINE" "${RUN_ARGS[@]}" "$@"
