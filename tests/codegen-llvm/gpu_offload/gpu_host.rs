//@ compile-flags: -Zoffload=Test -Zunstable-options -C opt-level=3  -Clto=fat
//@ no-prefer-dynamic
//@ needs-offload

// This test verifies that a kernel call is lowered to direct liboffload calls: device memory is
// allocated and filled before `olLaunchKernel`, mutable data is copied back after it, and the
// memory is freed after the queue is synchronized. See `builder/gpu_offload.rs` for details.

#![feature(gpu_offload)]
#![feature(rustc_attrs)]
#![no_main]

// CHECK-DAG: @.offload.name.[[K:[^ ]*kernel_1]] = private unnamed_addr constant [{{[0-9]+}} x i8] c"[[K]]{{\\00}}", align 1
// CHECK-DAG: @.offload.kernel.[[K]] = internal global [64 x ptr] zeroinitializer, align 8
// CHECK-DAG: declare ptr @__rust_offload_device(i32)
// CHECK-DAG: declare ptr @__rust_offload_kernel(ptr, ptr, ptr)
// CHECK-DAG: declare void @__rust_offload_check(ptr)
// CHECK-DAG: declare ptr @olMemAlloc(ptr, ptr, i32, i64, ptr)
// CHECK-DAG: declare ptr @olMemFree(ptr, ptr)
// CHECK-DAG: declare ptr @olMemcpy(ptr, ptr, ptr, ptr, ptr, i64)
// CHECK-DAG: declare ptr @olLaunchKernel(ptr, ptr, ptr, ptr, ptr, i64, ptr, ptr)
// CHECK-DAG: declare ptr @olSyncQueue(ptr)

// CHECK-LABEL: define{{( dso_local)?}} void @main()
// CHECK:   %.offload_args = alloca [16 x i8], align 8
// CHECK-NEXT:   %.offload_arg_ptrs = alloca [16 x i8], align 8
// CHECK-NEXT:   %.offload_arg_sizes = alloca [16 x i8], align 8
// CHECK-NEXT:   %.offload_dev_ptrs = alloca [16 x i8], align 8
// CHECK-NEXT:   %.offload_launch = alloca [40 x i8], align 8
// CHECK:   [[ST:%[0-9]+]] = tail call ptr @__rust_offload_device(i32 -1)
// CHECK:   [[KERNEL:%[0-9]+]] = tail call ptr @__rust_offload_kernel(ptr nonnull [[ST]], ptr nonnull @.offload.kernel.[[K]], ptr nonnull @.offload.name.[[K]])
// CHECK:   [[R:%[0-9]+]] = call ptr @olMemAlloc(ptr [[CTX:%[0-9]+]], ptr [[DEV:%[0-9]+]], i32 1, i64 1024, ptr nonnull %.offload_dev_ptrs)
// CHECK-NEXT:   call void @__rust_offload_check(ptr [[R]])
// CHECK-NEXT:   [[DX:%[0-9]+]] = load ptr, ptr %.offload_dev_ptrs, align 8
// CHECK-NEXT:   [[R:%[0-9]+]] = call ptr @olMemcpy(ptr [[Q:%[0-9]+]], ptr [[DX]], ptr [[DEV]], ptr nonnull %x, ptr null, i64 1024)
// CHECK:   call ptr @olMemAlloc(ptr [[CTX]], ptr [[DEV]], i32 1, i64 1024, ptr nonnull
// CHECK:   call ptr @olMemcpy(ptr [[Q]], ptr [[DY:%[0-9]+]], ptr [[DEV]], ptr nonnull %y, ptr null, i64 1024)
// CHECK:   store i64 3, ptr %.offload_launch, align 8
// CHECK:   [[R:%[0-9]+]] = call ptr @olLaunchKernel(ptr [[Q]], ptr [[DEV]], ptr [[KERNEL]], ptr nonnull %.offload_launch, ptr null, i64 2, ptr nonnull %.offload_arg_ptrs, ptr nonnull %.offload_arg_sizes)
// CHECK-NEXT:   call void @__rust_offload_check(ptr [[R]])
// Only the mutable `x` is copied back.
// CHECK-NEXT:   [[R:%[0-9]+]] = call ptr @olMemcpy(ptr [[Q]], ptr nonnull %x, ptr null, ptr [[DX]], ptr [[DEV]], i64 1024)
// CHECK-NEXT:   call void @__rust_offload_check(ptr [[R]])
// CHECK-NEXT:   [[R:%[0-9]+]] = call ptr @olSyncQueue(ptr [[Q]])
// CHECK-NEXT:   call void @__rust_offload_check(ptr [[R]])
// CHECK-NEXT:   [[R:%[0-9]+]] = call ptr @olMemFree(ptr [[CTX]], ptr [[DX]])
// CHECK-NEXT:   call void @__rust_offload_check(ptr [[R]])
// CHECK-NEXT:   [[R:%[0-9]+]] = call ptr @olMemFree(ptr [[CTX]], ptr [[DY]])
// CHECK-NEXT:   call void @__rust_offload_check(ptr [[R]])
// CHECK:  ret void

#[unsafe(no_mangle)]
fn main() {
    let mut x = [3.0; 256];
    let y = [1.0; 256];
    kernel_1(&mut x, &y);
    core::hint::black_box(&x);
    core::hint::black_box(&y);
}

pub fn kernel_1(x: &mut [f32; 256], y: &[f32; 256]) {
    core::offload::offload! {
        kernel = _kernel_1,
        workgroup_dim = [256, 1, 1],
        thread_dim = [32, 1, 1],
        args = (x, y),
    }
}

#[inline(never)]
pub fn _kernel_1(x: &mut [f32; 256], y: &[f32; 256]) {
    for i in 0..256 {
        x[i] = 21.0 + y[i];
    }
}









