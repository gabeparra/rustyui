#!/usr/bin/env bash
# Fetch and SHA-256-verify the native build dependencies that rustyui links statically on a host
# build:
#   - Intel oneAPI MKL 2024.2.0 (static VML, third_party/intel-mkl/README.md)
#   - Intel IPP ICV 2026.0.0 (static, third_party/intel-ippicv/README.md)
# Optionally, --with-ffmpeg also fetches PyAV's FFmpeg 8.1.3 libraries for bit-identical LTX-2.3
# video encoding (third_party/ffmpeg-pyav/README.md).
#
# Installs under ~/.local by default (the layout backend/build.rs searches first). CUDA 12.9 and
# cuDNN 9.19 are still required on the host; see README.md#build-details or use the container in
# dev/ for every dependency pinned together.
#
# Intel MKL and Intel IPP ICV are downloaded directly from Intel's and OpenCV's servers under
# Intel's own licences. Do not redistribute binaries built with them unless Intel's terms allow it.
set -euo pipefail

PREFIX="${HOME}/.local"
WITH_FFMPEG=0
FORCE=0

usage() {
  cat <<'EOF'
Usage: scripts/install-deps.sh [options]

Downloads and verifies Intel MKL 2024.2.0 and Intel IPP ICV 2026.0.0 into
~/.local (or --prefix DIR) so `cargo build --release` finds them automatically.

Options:
  --prefix DIR     Install prefix (default: ~/.local)
  --with-ffmpeg    Also download PyAV's FFmpeg 8.1.3 libraries (optional, for LTX-2.3 video)
  --force          Re-download and unpack even if already installed
  -h, --help       Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --prefix)
      [ $# -ge 2 ] || { echo "Missing value for --prefix" >&2; exit 2; }
      PREFIX=$2
      shift 2
      ;;
    --prefix=*)
      PREFIX=${1#--prefix=}
      shift
      ;;
    --with-ffmpeg)
      WITH_FFMPEG=1
      shift
      ;;
    --force)
      FORCE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

for cmd in curl sha256sum tar; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "Missing required tool: $cmd" >&2
    exit 1
  fi
done

if ! command -v dpkg-deb >/dev/null 2>&1 && ! command -v ar >/dev/null 2>&1; then
  echo "Need either dpkg-deb or ar (binutils) to unpack Intel MKL .deb packages." >&2
  exit 1
fi

mkdir -p "$PREFIX"
PREFIX=$(cd "$PREFIX" && pwd -P)

TMP_DIR=$(mktemp -d)
STAGE_DIRS=()
ACTIVE_BACKUP=""
ACTIVE_DEST=""
cleanup() {
  if [ -n "$ACTIVE_BACKUP" ] && [ -e "$ACTIVE_BACKUP" ] && [ ! -e "$ACTIVE_DEST" ]; then
    mv "$ACTIVE_BACKUP" "$ACTIVE_DEST" || true
  fi
  rm -rf "$TMP_DIR"
  for d in "${STAGE_DIRS[@]+"${STAGE_DIRS[@]}"}"; do
    rm -rf "$d"
  done
}
trap cleanup EXIT

has_all_files() {
  local root=$1
  shift
  local rel
  for rel in "$@"; do
    [ -f "$root/$rel" ] || return 1
  done
}

swap_staged() {
  local stage=$1
  local dest=$2
  local backup=""
  if [ -e "$dest" ]; then
    backup="${dest}.old.$$"
    rm -rf "$backup"
    ACTIVE_DEST="$dest"
    ACTIVE_BACKUP="$backup"
    mv "$dest" "$backup"
  fi
  if mv "$stage" "$dest"; then
    ACTIVE_DEST=""
    ACTIVE_BACKUP=""
    if [ -n "$backup" ]; then
      rm -rf "$backup"
    fi
  else
    if [ -n "$backup" ] && [ -e "$backup" ] && [ ! -e "$dest" ]; then
      mv "$backup" "$dest" || true
    fi
    ACTIVE_DEST=""
    ACTIVE_BACKUP=""
    return 1
  fi
}

unpack_deb() {
  local deb=$1
  local dest=$2
  if command -v dpkg-deb >/dev/null 2>&1; then
    dpkg-deb -x "$deb" "$dest"
    return
  fi
  local work="$TMP_DIR/deb-extract"
  rm -rf "$work"
  mkdir -p "$work"
  (cd "$work" && ar x "$deb")
  local data_tar=""
  for cand in "$work"/data.tar.*; do
    if [ -f "$cand" ]; then
      data_tar=$cand
      break
    fi
  done
  if [ -z "$data_tar" ]; then
    echo "Could not find data.tar.* inside $deb" >&2
    exit 1
  fi
  case "$data_tar" in
    *.zst) tar --zstd -xf "$data_tar" -C "$dest" ;;
    *.xz)  tar -xJf "$data_tar" -C "$dest" ;;
    *.gz)  tar -xzf "$data_tar" -C "$dest" ;;
    *)     tar -xf "$data_tar" -C "$dest" ;;
  esac
}

install_mkl() {
  local dest="$PREFIX/intel-mkl-2024.2.0"
  local required=(
    "opt/intel/oneapi/mkl/2024.2/lib/libmkl_intel_lp64.a"
    "opt/intel/oneapi/mkl/2024.2/lib/libmkl_sequential.a"
    "opt/intel/oneapi/mkl/2024.2/lib/libmkl_core.a"
  )
  if [ "$FORCE" -eq 0 ] && has_all_files "$dest" "${required[@]}"; then
    echo "[ok] Intel MKL 2024.2.0 already present in $dest"
    return
  fi
  echo "[fetch] Intel oneAPI MKL 2024.2.0 -> $dest"
  local dir="$TMP_DIR/mkl"
  mkdir -p "$dir"
  local base="https://apt.repos.intel.com/oneapi/pool/main"
  local files=(
    "intel-oneapi-mkl-core-2024.2-2024.2.0-663_amd64.deb"
    "intel-oneapi-mkl-core-devel-2024.2-2024.2.0-663_amd64.deb"
    "intel-oneapi-mkl-classic-include-2024.2-2024.2.0-663_amd64.deb"
    "intel-oneapi-mkl-classic-include-common-2024.2-2024.2.0-663_all.deb"
    "intel-oneapi-common-licensing-2024.2-2024.2.0-589_all.deb"
  )
  for f in "${files[@]}"; do
    curl -fsSLo "$dir/$f" "$base/$f"
  done
  (
    cd "$dir"
    sha256sum -c <<'EOF'
970f620c81941e738000bb1d247138512001951cf70fd3f7989c29bc6f267d16  intel-oneapi-mkl-core-2024.2-2024.2.0-663_amd64.deb
f2ab7f78792b078896c8f46e26eaafddd040c5a952dd5d7785c766c9f790ac94  intel-oneapi-mkl-core-devel-2024.2-2024.2.0-663_amd64.deb
c94cdf606963b0d2329ce9eebabf248cc1e4aaea55849a5477efd9eda0a68947  intel-oneapi-mkl-classic-include-2024.2-2024.2.0-663_amd64.deb
7091ad52eb772c3e1e85c10f00d25d6cd05206dc4b2f21e0560a881cf7f318cf  intel-oneapi-mkl-classic-include-common-2024.2-2024.2.0-663_all.deb
f4e94cbbacd38d7e75067419d53a71cbb9de8fdac6fdd438977d2f6fc0e87e4b  intel-oneapi-common-licensing-2024.2-2024.2.0-589_all.deb
EOF
  )
  local stage
  stage=$(mktemp -d "$PREFIX/.staging-mkl.XXXXXXXX")
  STAGE_DIRS+=("$stage")
  for f in "${files[@]}"; do
    unpack_deb "$dir/$f" "$stage"
  done
  has_all_files "$stage" "${required[@]}"
  swap_staged "$stage" "$dest"
  echo "[ok] Intel MKL 2024.2.0 installed"
}

has_ippicv() {
  local root=$1
  has_all_files "$root" \
    "ippicv_lnx/icv/lib/intel64/libippicv.a" \
    "ippicv_lnx/icv/include/ippicv.h" \
    "ippicv_lnx/icv/include/ippicv_defs.h" \
    "ippicv_lnx/icv/include/ippversion.h" \
    "ippicv_lnx/iw/include/iw/iw.h" \
    "ippicv_lnx/iw/include/iw/iw_image_transform.h" \
    "ippicv_lnx/iw/src/iw_core.c" \
    "ippicv_lnx/iw/src/iw_image.c" \
    "ippicv_lnx/iw/src/iw_image_transform_resize.c" \
    "ippicv_lnx/iw/src/iw_own.cpp" \
    || return 1
  local c_count
  c_count=$(find "$root/ippicv_lnx/iw/src" -maxdepth 1 -name '*.c' | wc -l)
  [ "$c_count" -ge 30 ]
}

install_ippicv() {
  local dest="$PREFIX/ippicv-2026.0.0"
  if [ "$FORCE" -eq 0 ] && has_ippicv "$dest"; then
    echo "[ok] Intel IPP ICV 2026.0.0 already present in $dest"
    return
  fi
  echo "[fetch] Intel IPP ICV 2026.0.0 -> $dest"
  local tgz="$TMP_DIR/ippicv.tgz"
  curl -fsSLo "$tgz" \
    "https://raw.githubusercontent.com/opencv/opencv_3rdparty/406d398c436d0465c8e53dd432d9ecd9301d5f4a/ippicv/ippicv_2026.0.0_lnx_intel64_20260327_general.tgz"
  echo "5198d6f76e61d5aa0fa5dde72cc22947af1a86efbf49d08b90d374699c811fd0  $tgz" | sha256sum -c
  local stage
  stage=$(mktemp -d "$PREFIX/.staging-ippicv.XXXXXXXX")
  STAGE_DIRS+=("$stage")
  tar -xzf "$tgz" -C "$stage"
  has_ippicv "$stage"
  swap_staged "$stage" "$dest"
  echo "[ok] Intel IPP ICV 2026.0.0 installed"
}

install_ffmpeg() {
  local dest="$PREFIX/ffmpeg-8.1.3-pyav"
  local required=(
    "lib/libavcodec.so.62"
    "lib/libx264.so.165"
  )
  if [ "$FORCE" -eq 0 ] && has_all_files "$dest" "${required[@]}"; then
    echo "[ok] PyAV FFmpeg 8.1.3 already present in $dest"
    return
  fi
  echo "[fetch] PyAV FFmpeg 8.1.3 -> $dest"
  local tgz="$TMP_DIR/ffmpeg.tgz"
  curl -fsSLo "$tgz" \
    "https://github.com/PyAV-Org/pyav-ffmpeg/releases/download/8.1.3-1/ffmpeg-manylinux-x86_64.tar.gz"
  echo "4d59bd414a731e2876c0b4cc88f5435385904727d47b0b7da5c5530048423099  $tgz" | sha256sum -c
  local stage
  stage=$(mktemp -d "$PREFIX/.staging-ffmpeg.XXXXXXXX")
  STAGE_DIRS+=("$stage")
  tar -xzf "$tgz" -C "$stage" lib
  has_all_files "$stage" "${required[@]}"
  swap_staged "$stage" "$dest"
  echo "[ok] PyAV FFmpeg 8.1.3 installed (set RUSTYUI_FFMPEG_LIB=$dest/lib for exact LTX-2.3 encoding)"
}

install_mkl
install_ippicv
if [ "$WITH_FFMPEG" -eq 1 ]; then
  install_ffmpeg
fi

echo
echo "Done. Intel MKL and IPP ICV are under Intel's own licences; do not redistribute binaries"
echo "built with them unless Intel's terms allow it."

if [ "$PREFIX" != "$HOME/.local" ]; then
  echo
  echo "Installed into a custom prefix; export these before cargo build:"
  echo "  export MKLROOT=\"$PREFIX/intel-mkl-2024.2.0/opt/intel/oneapi/mkl/2024.2\""
  echo "  export IPPICV_ROOT=\"$PREFIX/ippicv-2026.0.0/ippicv_lnx\""
fi

# Non-fatal reminder for CUDA 12.9 and cuDNN 9.19
if [ -z "${CUDA_ROOT:-}${CUDA_PATH:-}" ] && ! command -v nvcc >/dev/null 2>&1 && [ ! -x "$HOME/.local/cuda-12.9/bin/nvcc" ] && [ ! -x /usr/local/cuda/bin/nvcc ]; then
  echo
  echo "Note: no CUDA toolkit (nvcc) was found yet. Install CUDA 12.9 and cuDNN 9.19 (or use dev/build-image.sh)."
elif [ -z "${CUDNN_ROOT:-}" ] && [ ! -d "$HOME/.local/cudnn-9.19.0-cu12" ]; then
  echo
  echo "Note: ~/.local/cudnn-9.19.0-cu12 was not found. Set CUDNN_ROOT if cuDNN 9.19 is installed elsewhere."
fi
