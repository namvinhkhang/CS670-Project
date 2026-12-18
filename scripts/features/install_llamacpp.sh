#!/usr/bin/env bash
# llama.cpp for the Qwen3-VL-Embedding-8B GGUF pilot (compare with the own int8 version in scripts/features/qwen8b_pilot.py).
#
# Vulkan backend, NOT HIP: a HIP build links the system-wide ROCm install, the stack suspected in the 2026-11-28 freeze
# (see CLAUDE.md, Environment). Vulkan uses the Mesa RADV driver and never touches libhsa.
#
# Usage:
#   scripts/features/install_llamacpp.sh build      # clone the pinned tag into $LLAMA_DIR (default $HOME/opt/llama.cpp) and build llama-server (no sudo)
#   scripts/features/install_llamacpp.sh download   # Q8_0 GGUF (7.5 GiB) + f16 vision projector (1.08 GiB) into $GGUF_DIR (default $HOME/models/Qwen3-VL-Embedding-8B-GGUF)
#   scripts/features/install_llamacpp.sh serve      # start the embedding server on 127.0.0.1:8080 (foreground, Ctrl-C to stop)
# Then, in a second terminal (only while no PyTorch GPU job runs):
#   HF_HUB_OFFLINE=1 $HOME/miniconda3/envs/movienet/bin/python -I scripts/features/qwen8b_pilot.py gguf
#   $HOME/miniconda3/envs/movienet/bin/python -I scripts/features/qwen8b_pilot.py compare
# Watch VRAM while it serves: watch -n 2 rocm-smi --showmeminfo vram   (expect about 10 to 11 GiB in total, stop if near 14)
set -euo pipefail

TAG=${LLAMA_TAG:-b12457}  # 2026-11-17: has Qwen3-VL and image input on /v1/embeddings (PR 29556, merged 2026-09-28)
SRC=${LLAMA_DIR:-$HOME/opt/llama.cpp}
GGUF_DIR=${GGUF_DIR:-$HOME/models/Qwen3-VL-Embedding-8B-GGUF}
REPO=gorse-io/Qwen3-VL-Embedding-8B-GGUF
MODEL=Qwen3-VL-Embedding-8B-Q8_0.gguf
MMPROJ=mmproj-Qwen3-VL-Embedding-8B-F16.gguf
HF=$HOME/miniconda3/envs/movienet/bin/hf

build() {
  local missing=()
  for p in cmake git gcc vulkan-icd-loader vulkan-radeon vulkan-headers spirv-headers shaderc vulkan-tools; do
    pacman -Q "$p" > /dev/null 2>&1 || missing+=("$p")
  done
  if (( ${#missing[@]} )); then
    echo "missing packages, install them first:  sudo pacman -S --needed ${missing[*]}"
    exit 1
  fi
  vulkaninfo --summary 2> /dev/null | grep -E "deviceName|deviceType" || { echo "vulkaninfo sees no GPU"; exit 1; }
  [[ -d $SRC ]] || git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp "$SRC"
  # no embedded chat UI: this tag downloads the newest UI bundle, whose file names fail its own asset check; the embedding server needs no UI
  rm -rf "$SRC/build/ui/apps/chat/dist"
  cmake -S "$SRC" -B "$SRC/build" -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF
  cmake --build "$SRC/build" --config Release --target llama-server -j "$(nproc)"
  "$SRC/build/bin/llama-server" --version
  "$SRC/build/bin/llama-server" --list-devices  # the RX 9070 XT should be listed; note its name (Vulkan0 or Vulkan1) for VK_DEVICE
}

download() {
  mkdir -p "$GGUF_DIR"
  HF_HUB_OFFLINE=0 "$HF" download "$REPO" "$MODEL" "$MMPROJ" --local-dir "$GGUF_DIR"
  ls -la "$GGUF_DIR"
}

serve() {
  # --pooling last + the embedder's prompt (sent by the client) = the bundled Qwen3VLEmbedder's last-token embedding.
  # VK_DEVICE pins the discrete card: the 9800X3D's iGPU is a second Vulkan device and must not get layers.
  # -c 4096 split over -np 4 slots = 1,024 tokens each; one frame is about 120 tokens. -ub must hold a whole prompt.
  exec "$SRC/build/bin/llama-server" -m "$GGUF_DIR/$MODEL" --mmproj "$GGUF_DIR/$MMPROJ" \
    --device "${VK_DEVICE:-Vulkan0}" -ngl 99 --embeddings --pooling last \
    -c 4096 -np 4 -b 2048 -ub 2048 --host 127.0.0.1 --port 8080
}

case "${1:-}" in
  build) build ;;
  download) download ;;
  serve) serve ;;
  *) echo "usage: $0 build|download|serve"; exit 1 ;;
esac
