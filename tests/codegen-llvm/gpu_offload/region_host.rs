//@ compile-flags: -Zoffload=Test -Zunstable-options -C opt-level=1 -Clto=fat
//@ no-prefer-dynamic
//@ needs-offload
//@ edition: 2024
//@ aux-crate: offload_strategies=offload_strategies.rs

// This test verifies that a `Region` kernel argument is mapped like a slice.
#![feature(abi_gpu_kernel)]
#![feature(core_intrinsics)]
#![feature(gpu_offload)]
#![feature(rustc_attrs)]
#![no_main]

// The slice is split into (ptr, len). Its size is `len * size_of::<f32>()` (16 here), it is copied
// to the device and back, and its length is passed as a scalar.
// CHECK-LABEL: define{{( dso_local)?}} void @main()
// CHECK: [[R:%[0-9]+]] = call ptr @olMemAlloc(ptr [[CTX:%[0-9]+]], ptr [[DEV:%[0-9]+]], i32 1, i64 16, ptr nonnull %.offload_dev_ptrs)
// CHECK: [[DPTR:%[0-9]+]] = load ptr, ptr %.offload_dev_ptrs, align 8
// CHECK-NEXT: call ptr @olMemcpy(ptr [[Q:%[0-9]+]], ptr [[DPTR]], ptr [[DEV]], ptr nonnull %x, ptr null, i64 16)
// CHECK: store ptr [[DPTR]], ptr %.offload_args, align 8
// CHECK: call ptr @olLaunchKernel(ptr [[Q]], ptr [[DEV]], ptr {{%[0-9]+}}, ptr nonnull %.offload_launch, ptr null, i64 2, ptr nonnull %.offload_arg_ptrs, ptr nonnull %.offload_arg_sizes)
// CHECK: call ptr @olMemcpy(ptr [[Q]], ptr nonnull %x, ptr null, ptr [[DPTR]], ptr [[DEV]], i64 16)
// CHECK: call ptr @olSyncQueue(ptr [[Q]])
// CHECK: call ptr @olMemFree(ptr [[CTX]], ptr [[DPTR]])

extern crate core;

use core::offload::Region;

use offload_strategies::Dummy;




#[unsafe(no_mangle)]
fn main() {
    let mut x = [0.0f32; 4];
    core::offload::offload! {
        kernel = foo,
        args = (Region::<f32, Dummy>::new(&mut x as &mut [f32]),),
    };
}

fn foo(region: Region<'_, f32, Dummy>) {
    unreachable!();
}
