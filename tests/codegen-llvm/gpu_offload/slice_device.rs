//@ add-minicore
//@ revisions: amdgpu nvptx spirv
//@[nvptx] compile-flags: -Copt-level=3 -Zunstable-options -Zoffload=Device --target nvptx64-nvidia-cuda --crate-type=rlib
//@[nvptx] needs-llvm-components: nvptx
//@[amdgpu] compile-flags: -Copt-level=3 -Zunstable-options -Zoffload=Device --target amdgcn-amd-amdhsa -Ctarget-cpu=gfx900 --crate-type=rlib
//@[amdgpu] needs-llvm-components: amdgpu
//@[spirv] compile-flags: -Copt-level=3 -Zunstable-options -Zoffload=Device --target spirv64-unknown-unknown --crate-type=rlib
//@[spirv] needs-llvm-components: spirv
//@ no-prefer-dynamic
//@ needs-offload

#![feature(abi_gpu_kernel, rustc_attrs, no_core)]
#![no_core]

extern crate minicore;

// The slice is split into one i64 per element on nvptx, matching the host's (ptr, len) arguments.
// CHECK: ; Function Attrs
// nvptx-NEXT: define ptx_kernel void @foo
// amdgpu-NEXT: define amdgpu_kernel void @foo
// spirv-NEXT: define spir_kernel void @foo
// nvptx-SAME: (i64 %0, i64 %1)
// amdgpu-SAME: ptr noalias {{.*}} %0, i64 {{.*}} %1
// spirv-SAME: (ptr addrspace(1) {{.*}} %0, i64 {{.*}} %1)
// CHECK-NEXT: entry:
// CHECK-NEXT: ret void
// CHECK-NEXT: }

#[unsafe(no_mangle)]
#[rustc_offload_kernel]
pub unsafe extern "gpu-kernel" fn foo(x: &[f32]) {}
