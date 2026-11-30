//@ compile-flags: -Zoffload=Test -Zunstable-options -C opt-level=3  -Clto=fat
//@ no-prefer-dynamic
//@ needs-offload

// This test verifies that the offload intrinsic is correctly lowered even when the caller
// contains control flow.

#![feature(abi_gpu_kernel)]
#![feature(gpu_offload)]
#![feature(rustc_attrs)]
#![no_main]

// The read-only `A` is copied to the device in every iteration, but never copied back.
// CHECK-LABEL: define{{( dso_local)?}} void @main()
// CHECK: bb3:
// CHECK: call ptr @__rust_offload_device(i32 -1)
// CHECK: call ptr @olMemAlloc({{.*}}, i32 1, i64 24, ptr nonnull %.offload_dev_ptrs)
// CHECK: call ptr @olMemcpy(ptr [[Q:%[0-9]+]], ptr [[DPTR:%[0-9]+]], ptr {{%[0-9]+}}, ptr nonnull %A, ptr null, i64 24)
// CHECK: call ptr @olLaunchKernel(ptr [[Q]], {{.*}}, i64 1, ptr nonnull %.offload_arg_ptrs, ptr nonnull %.offload_arg_sizes)
// CHECK-NOT: call ptr @olMemcpy
// CHECK: call ptr @olSyncQueue(ptr [[Q]])
// CHECK: call ptr @olMemFree({{.*}}, ptr [[DPTR]])
// CHECK: br i1 %exitcond.not, label %bb4, label %bb3


#[unsafe(no_mangle)]
unsafe fn main() {
    let A = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0];

    for i in 0..100 {
        core::offload::offload! {
            kernel = foo,
            workgroup_dim = [256, 1, 1],
            thread_dim = [32, 1, 1],
            args = (A.as_ptr() as *const [f32; 6],),
        }
    }
}

unsafe extern "C" {
    pub fn foo(A: *const [f32; 6]) -> ();
}
