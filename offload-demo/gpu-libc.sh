#!/bin/bash
# Builds LLVM's GPU libc with the in-tree LLVM and installs its bitcode into the stage1 sysroot,
# where the llvm-bitcode-linker finds it for `#[link(name = "c")]`.
# Usage: ./gpu-libc.sh [nvptx|intel]...   (default: both)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
LLVM=$ROOT/build/x86_64-unknown-linux-gnu/llvm/bin
SYSROOT=${STAGE1:-$ROOT/build/host/stage1}
for kind in "${@:-nvptx intel}"; do for k in $kind; do
  case $k in
    nvptx) LIBC_TRIPLE=nvptx64-nvidia-cuda; RUST_TARGET=nvptx64-nvidia-cuda ;;
    intel) LIBC_TRIPLE=spirv64-intel-unknown; RUST_TARGET=spirv64-intel-unknown ;;
    *) echo "unknown target $k"; exit 1 ;;
  esac
  BUILD=$ROOT/build/libc-$k
  INSTALL=$ROOT/build/libc-$k-install
  cmake -G Ninja -S "$ROOT/src/llvm-project/runtimes" -B "$BUILD" \
    -DLLVM_ENABLE_RUNTIMES=libc -DLLVM_LIBC_FULL_BUILD=ON \
    -DLIBC_TARGET_TRIPLE=$LIBC_TRIPLE \
    -DCMAKE_C_COMPILER="$LLVM/clang" -DCMAKE_CXX_COMPILER="$LLVM/clang++" \
    -DLIBC_LLVM_LINK="$LLVM/llvm-link" \
    -DCMAKE_BUILD_TYPE=Release -DLLVM_INCLUDE_TESTS=OFF -DLIBC_INCLUDE_TESTS=OFF \
    -DCMAKE_INSTALL_PREFIX="$INSTALL" > /dev/null
  ninja -C "$BUILD" install > /dev/null
  DEST=$SYSROOT/lib/rustlib/$RUST_TARGET/lib/self-contained
  mkdir -p "$DEST"
  cp "$INSTALL/lib/$LIBC_TRIPLE/libc.bc" "$DEST/"
  echo "installed $LIBC_TRIPLE libc.bc into $DEST"
done; done
