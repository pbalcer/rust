//@ compile-flags: -C opt-level=3
//@ needs-offload

// The compiler only names kernels: `kernel_of` returns a handle with the symbol name of the
// device kernel, which offload runtime libraries look up in the embedded device image.

#![feature(gpu_offload)]
#![crate_type = "lib"]

#[core::offload::offload_kernel]
fn kernel(x: *mut f32) {
    unsafe { *x = 1.0 };
}

// CHECK: @[[NAME:[^ ]+]] = {{.*}}constant [{{[0-9]+}} x i8] c"_RNvC{{[^"]*}}6kernel\00"
// CHECK-LABEL: @name(
// CHECK: ret { ptr, i64 } { ptr @[[NAME]], i64 [[LEN:[0-9]+]] }
#[unsafe(no_mangle)]
pub fn name() -> &'static core::ffi::CStr {
    core::offload::kernel_of(kernel).name()
}
