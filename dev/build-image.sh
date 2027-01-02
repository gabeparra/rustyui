#!/usr/bin/env bash
# Build rustyui's dev image (dev/Containerfile, context dev/), tagged by tag.sh. The image's user
# takes your user name, UID, and GID so its ~/.local paths match the host (see the Containerfile).
# Uses Docker when available and reachable, otherwise Podman; set CONTAINER_ENGINE=docker|podman
# to choose explicitly.
set -euo pipefail

DIR=$(cd "$(dirname "$0")" && pwd)
TAG=$("$DIR/tag.sh")

if [ "$(id -u)" -eq 0 ]; then
  echo "Do not run dev/build-image.sh as root; run it as your normal user so the image matches your host UID/GID." >&2
  exit 1
fi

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
"$ENGINE" build \
  --build-arg "DEV_USER=$(id -un)" \
  --build-arg "DEV_UID=$(id -u)" \
  --build-arg "DEV_GID=$(id -g)" \
  -f "$DIR/Containerfile" \
  -t "localhost/rustyui-dev:$TAG" \
  "$DIR"
echo "localhost/rustyui-dev:$TAG"
