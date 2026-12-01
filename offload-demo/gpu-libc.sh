#!/bin/bash
# Builds LLVM's GPU libc for nvptx64 with the in-tree LLVM, and installs its bitcode into the
# stage1 sysroot, where the llvm-bitcode-linker finds it for `#[link(name = "c")]`.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
LLVM=$ROOT/build/x86_64-unknown-linux-gnu/llvm/bin
BUILD=$ROOT/build/libc-nvptx
INSTALL=$ROOT/build/libc-nvptx-install
SYSROOT=${STAGE1:-$ROOT/build/host/stage1}
cmake -G Ninja -S "$ROOT/src/llvm-project/runtimes" -B "$BUILD" \
  -DLLVM_ENABLE_RUNTIMES=libc -DLLVM_LIBC_FULL_BUILD=ON \
  -DLIBC_TARGET_TRIPLE=nvptx64-nvidia-cuda \
  -DCMAKE_C_COMPILER="$LLVM/clang" -DCMAKE_CXX_COMPILER="$LLVM/clang++" \
  -DLIBC_LLVM_LINK="$LLVM/llvm-link" \
  -DCMAKE_BUILD_TYPE=Release -DLLVM_INCLUDE_TESTS=OFF -DLIBC_INCLUDE_TESTS=OFF \
  -DCMAKE_INSTALL_PREFIX="$INSTALL"
ninja -C "$BUILD" install
DEST=$SYSROOT/lib/rustlib/nvptx64-nvidia-cuda/lib/self-contained
mkdir -p "$DEST"
cp "$INSTALL/lib/nvptx64-nvidia-cuda/libc.bc" "$DEST/"
echo "installed libc.bc into $DEST"
