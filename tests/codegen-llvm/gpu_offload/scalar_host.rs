//@ compile-flags: -Zoffload=Test -Zunstable-options -C opt-level=1 -Clto=fat
//@ no-prefer-dynamic
//@ needs-offload

// This test verifies that the offload intrinsic is properly handling scalar args, passing them to
// the kernel as i64

#![feature(abi_gpu_kernel)]
#![feature(gpu_offload)]
#![feature(rustc_attrs)]
#![no_main]

// CHECK: define{{( dso_local)?}} void @main()
// CHECK-NOT: define
// CHECK: store float 4.200000e+01, ptr [[TMP:%[^,]+]], align 4
// CHECK: [[VAL:%[0-9]+]] = load i32, ptr [[TMP]], align 4
// The pointer argument goes in slot 0, the scalar is widened to i64 and goes in slot 1.
// CHECK: store ptr %.offload_args, ptr %.offload_arg_ptrs, align 8
// CHECK: [[SLOT1:%[0-9]+]] = getelementptr inbounds nuw i8, ptr %.offload_args, i64 8
// CHECK-NEXT: [[PTR1:%[0-9]+]] = getelementptr inbounds nuw i8, ptr %.offload_arg_ptrs, i64 8
// CHECK-NEXT: store ptr [[SLOT1]], ptr [[PTR1]], align 8
// CHECK-NEXT: [[SIZE1:%[0-9]+]] = getelementptr inbounds nuw i8, ptr %.offload_arg_sizes, i64 8
// CHECK-NEXT: store i64 8, ptr [[SIZE1]], align 8
// CHECK-NEXT: [[VAL_I64:%[0-9]+]] = zext i32 [[VAL]] to i64
// CHECK-NEXT: store i64 [[VAL_I64]], ptr [[SLOT1]], align 8
// CHECK: call ptr @olLaunchKernel({{.*}}, i64 2, ptr nonnull %.offload_arg_ptrs, ptr nonnull %.offload_arg_sizes)


#[unsafe(no_mangle)]
fn main() {
    let mut x = 0.0f32;
    let k = core::hint::black_box(42.0f32);

    core::offload::offload! {
        kernel = foo,
        args = (&mut x as *mut f32, k),
    }
}

unsafe extern "C" {
    pub fn foo(x: *mut f32, k: f32);
}
