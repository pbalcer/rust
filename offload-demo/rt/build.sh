#!/bin/bash
# Usage: ./build.sh sync|async|std|lanes|closure nvptx|intel [sm_XX]
# Builds the offload_rt runtime crate, then the three std::offload passes of demo_<name>.rs.
# Kernels use std, which needs LLVM's GPU libc in the sysroot (../gpu-libc.sh).
set -euo pipefail
DEMO=${1:?usage: build.sh sync|async|std|lanes|closure nvptx|intel [sm_XX]}
KIND=${2:?usage: build.sh sync|async|std|lanes|closure nvptx|intel [sm_XX]}
STAGE1=${STAGE1:-$(cd "$(dirname "$0")/../.." && pwd)/build/host/stage1}
RUSTC=${RUSTC:-$STAGE1/bin/rustc}
HOSTLIB=$STAGE1/lib/rustlib/x86_64-unknown-linux-gnu/lib   # libLLVMOffload.so
export PATH=/usr/local/cuda/bin:$PATH
D=$(cd "$(dirname "$0")" && pwd); O=$D/out-$DEMO-$KIND; mkdir -p "$O"; cd "$O"
SRC=$D/demo_$DEMO.rs
COMMON=(-Zunstable-options -Csymbol-mangling-version=v0 -Clto=fat -Copt-level=3 --edition 2024)
case $KIND in
  nvptx) DEV=(--target nvptx64-nvidia-cuda -Ctarget-cpu=${3:-sm_86} -Cunsafe-allow-abi-mismatch=target-cpu); IMG=demo.ptx ;;
  intel) DEV=(--target spirv64-intel-unknown); IMG=demo.spv ;;
  *) echo "unknown kind $KIND"; exit 1 ;;
esac
RT=(--extern offload_rt=$O/liboffload_rt.rlib -L $HOSTLIB)
"$RUSTC" "$D/../offload_rt/lib.rs" --crate-type rlib --crate-name offload_rt --edition 2024 -Copt-level=3 -Cembed-bitcode=yes -o liboffload_rt.rlib
"$RUSTC" "$SRC" "${COMMON[@]}" "${RT[@]}" -Zoffload=HostMetadata=$O/demo.manifest --emit metadata -o demo.rmeta
# The runtime is compiled for the device too: single-source demos (closure kernels) are type-checked
# there as a whole, including their host code.
mkdir -p dev
"$RUSTC" "$D/../offload_rt/lib.rs" --crate-type rlib --crate-name offload_rt --edition 2024 -Copt-level=3 -Cembed-bitcode=yes -Cpanic=abort "${DEV[@]}" -o dev/liboffload_rt.rlib
"$RUSTC" "$SRC" "${COMMON[@]}" --extern offload_rt=$O/dev/liboffload_rt.rlib -Zoffload=Device=$O/demo.manifest -Cpanic=abort "${DEV[@]}" --crate-type cdylib -o $IMG
"$RUSTC" "$SRC" "${COMMON[@]}" "${RT[@]}" -Cembed-bitcode=yes -Zoffload=Host=$O/$IMG -Clink-arg=-Wl,-rpath,$HOSTLIB -o demo
echo "built $O/demo"
