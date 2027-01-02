#!/usr/bin/env bash
# Run a command in rustyui's dev container (the image tag.sh names; dev/build-image.sh builds it),
# as your user, with the GPU:
#   dev/run.sh sh -c 'cd frontend && bun install --frozen-lockfile && bun run build'
#   dev/run.sh cargo build --release
#   dev/run.sh cargo test --release -p rustyui-backend
#   dev/run.sh                      (a shell)
# Uses Docker when available and reachable, otherwise Podman; set CONTAINER_ENGINE=docker|podman
# to choose explicitly. Set RUSTYUI_DEV_GPU=0 to run without GPU passthrough (for example, to
# build or run unit tests with the CUDA stub on a CPU-only machine).
#
# The repository is mounted where it is on the host and builds go to target-dev/, so the host's
# own target/ stays as it is. A ComfyUI install (COMFYUI_DIR, default ~/ComfyUI) has its models
# mounted read-only and its input and output folders writable; RUSTYUI_MODELS overrides the models
# folder. When running rustyui-backend, --models and --out paths (including new external output
# directories and .mp4 file parents) are mounted automatically, and --models=/--out= are normalized
# to separate arguments. RUSTYUI_DEV_MOUNTS adds more read-only folders (space-separated), for
# example where model symlinks point. The network is the host's: a backend started here listens on
# the host's loopback like an installed one, so give it another --listen port while another copy runs.
set -euo pipefail

DIR=$(cd "$(dirname "$0")" && pwd -L)
REPO=$(cd "$DIR/.." && pwd -L)
REPO_REAL=$(cd "$DIR/.." && pwd -P)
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

resolve_repo_path() {
  local raw=$1
  case "$raw" in
    /*) printf '%s\n' "$raw" ;;
    *)  printf '%s\n' "$REPO/$raw" ;;
  esac
}

add_mount() {
  local dir=$1
  local mode=${2:-rw}
  [ -d "$dir" ] || return 0
  local logical real
  logical=$(cd "$dir" && pwd -L)
  real=$(cd "$dir" && pwd -P)

  # Skip mounting the logical path only when mode is rw and the mounted repo already covers it.
  # Do not return early: a symlink inside the repo may resolve to a physical target outside it.
  local skip_logical=0
  if [ "$mode" = "rw" ] && [ -n "${MOUNTED[$REPO]+x}" ]; then
    if [ "$logical" = "$REPO" ] || [[ "$logical" == "$REPO/"* ]]; then
      skip_logical=1
    fi
  fi

  if [ "$skip_logical" -eq 0 ] && [ -z "${MOUNTED[$logical]+x}" ]; then
    MOUNTED[$logical]=1
    if [ "$mode" = "ro" ]; then
      MOUNT_ARGS+=(-v "$logical:$logical:ro")
    else
      MOUNT_ARGS+=(-v "$logical:$logical")
    fi
  fi

  # If the directory path traverses a symlink, also mount its resolved target unless it is a rw
  # path physically inside the mounted repository.
  if [ "$real" != "$logical" ] && [ -z "${MOUNTED[$real]+x}" ]; then
    if [ "$mode" = "rw" ] && [ -n "${MOUNTED[$REPO]+x}" ]; then
      if [ "$real" = "$REPO_REAL" ] || [[ "$real" == "$REPO_REAL/"* ]]; then
        return 0
      fi
    fi
    MOUNTED[$real]=1
    if [ "$mode" = "ro" ]; then
      MOUNT_ARGS+=(-v "$real:$real:ro")
    else
      MOUNT_ARGS+=(-v "$real:$real")
    fi
  fi
}

add_out_mount() {
  local raw=$1
  [ -n "$raw" ] || return 0
  local target
  target=$(resolve_repo_path "$raw")
  local dir_to_mount
  if [ -f "$target" ] || [[ "$target" == *.mp4 ]]; then
    dir_to_mount=$(dirname "$target")
  else
    dir_to_mount=$target
  fi
  mkdir -p "$dir_to_mount"
  add_mount "$dir_to_mount" rw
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

# For rustyui-backend invocations, auto-mount --models/--out (creating external output dirs or
# .mp4 parents so outputs persist past --rm) and normalize --models=/--out= to separate arguments.
ARGS=("$@")
CMD_ARGS=()
if [[ "${ARGS[0]}" == *rustyui-backend ]]; then
  for ((i = 0; i < ${#ARGS[@]}; i++)); do
    arg=${ARGS[$i]}
    case "$arg" in
      --models)
        CMD_ARGS+=("$arg")
        if ((i + 1 < ${#ARGS[@]})); then
          val=${ARGS[$((i + 1))]}
          CMD_ARGS+=("$val")
          add_mount "$(resolve_repo_path "$val")" ro
          i=$((i + 1))
        fi
        ;;
      --models=*)
        val=${arg#--models=}
        CMD_ARGS+=(--models "$val")
        add_mount "$(resolve_repo_path "$val")" ro
        ;;
      --out)
        CMD_ARGS+=("$arg")
        if ((i + 1 < ${#ARGS[@]})); then
          val=${ARGS[$((i + 1))]}
          CMD_ARGS+=("$val")
          add_out_mount "$val"
          i=$((i + 1))
        fi
        ;;
      --out=*)
        val=${arg#--out=}
        CMD_ARGS+=(--out "$val")
        add_out_mount "$val"
        ;;
      *)
        CMD_ARGS+=("$arg")
        ;;
    esac
  done
else
  CMD_ARGS=("$@")
fi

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

exec "$ENGINE" "${RUN_ARGS[@]}" "${CMD_ARGS[@]}"
