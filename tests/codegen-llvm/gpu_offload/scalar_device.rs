//@ add-minicore
//@ revisions: amdgpu nvptx spirv
//@[nvptx] compile-flags: -Copt-level=0 -Zunstable-options -Zoffload=Device --target nvptx64-nvidia-cuda --crate-type=rlib
//@[nvptx] needs-llvm-components: nvptx
//@[amdgpu] compile-flags: -Copt-level=0 -Zunstable-options -Zoffload=Device --target amdgcn-amd-amdhsa -Ctarget-cpu=gfx900 --crate-type=rlib
//@[amdgpu] needs-llvm-components: amdgpu
//@[spirv] compile-flags: -Copt-level=0 -Zunstable-options -Zoffload=Device --target spirv64-unknown-unknown --crate-type=rlib
//@[spirv] needs-llvm-components: spirv
//@ no-prefer-dynamic
//@ needs-offload

// An `#[offload_kernel]` takes its parameters as one tuple, passed by value; this is the kernel as
// expanded on the device. Offload runtimes pass the tuple, built on the host, as the kernel's only
// argument.

#![feature(abi_gpu_kernel, rustc_attrs, no_core)]
#![no_core]

extern crate minicore;

// CHECK: ; Function Attrs
// nvptx-NEXT: define ptx_kernel void @foo([2 x i64] %0)
// amdgpu-NEXT: define amdgpu_kernel void @foo(ptr addrspace(4) {{.*}}byref([16 x i8]) align 8 {{.*}}%0)
// spirv-NEXT: define spir_kernel void @foo(ptr {{.*}}byval({ [16 x i8] }) align 8 {{.*}}%0)
#[unsafe(no_mangle)]
#[rustc_offload_kernel]
pub unsafe extern "gpu-kernel" fn foo(args: (*mut f32, f32)) {
    let (x, k) = args;
    unsafe {
        *x = k;
    };
}

// A single-scalar tuple is passed directly on nvptx and amdgpu, and `byval` like any other tuple
// on SPIR-V, so SPIR-V kernels have one ABI path.
// CHECK: ; Function Attrs
// nvptx-NEXT: define ptx_kernel void @bar(ptr %args)
// amdgpu-NEXT: define amdgpu_kernel void @bar(ptr %args)
// spirv-NEXT: define spir_kernel void @bar(ptr {{.*}}byval({ [8 x i8] }) align 8 {{.*}}%0)
#[unsafe(no_mangle)]
#[rustc_offload_kernel]
pub unsafe extern "gpu-kernel" fn bar(args: (*mut u32,)) {
    unsafe {
        *args.0 = 1;
    };
}
