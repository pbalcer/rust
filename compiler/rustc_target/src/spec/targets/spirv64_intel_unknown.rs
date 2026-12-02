use crate::spec::{
    Arch, LinkSelfContainedDefault, LinkerFlavor, MergeFunctions, PanicStrategy, Target,
    TargetMetadata, TargetOptions,
};

/// 64-bit SPIR-V compute kernels for Intel GPUs (Level Zero). Unlike `spirv64-unknown-unknown`,
/// this uses LLVM's Intel SPIR-V conventions: functions live in the CodeSectionINTEL address space
/// (`P9`), so function pointers (`SPV_INTEL_function_pointers`) work, which `std`'s formatting
/// needs. `std` is built on LLVM's GPU libc for `spirv64-intel`.
pub(crate) fn target() -> Target {
    Target {
        arch: Arch::SpirV,
        data_layout: "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1-P9-A0".into(),
        llvm_target: "spirv64-intel-unknown".into(),
        metadata: TargetMetadata {
            description: Some("64-bit SPIR-V compute kernels for Intel GPUs".into()),
            tier: Some(3),
            host_tools: Some(false),
            std: Some(false),
        },
        pointer_width: 64,

        options: TargetOptions {
            vendor: "intel".into(),
            // Address space 0 is private memory (`Function`) on SPIR-V; like clang for SYCL and
            // HIP/CUDA, use Generic pointers by default.
            default_address_space: rustc_abi::AddressSpace(4),

            linker_flavor: LinkerFlavor::Llbc,

            max_atomic_width: Some(64),

            // Unwinding is neither feasible nor useful on GPUs.
            panic_strategy: PanicStrategy::Abort,

            // Needed to use `dylib` and `bin` crate types and the linker.
            dynamic_linking: true,
            only_cdylib: true,

            // The llvm-bitcode-linker links the bitcode and lowers it to SPIR-V.
            obj_is_bitcode: true,

            is_like_gpu: true,

            dll_prefix: "".into(),
            dll_suffix: ".spv".into(),
            exe_suffix: ".spv".into(),

            // Kernels must not call other kernels.
            merge_functions: MergeFunctions::Disabled,

            supports_stack_protector: false,

            link_self_contained: LinkSelfContainedDefault::True,

            static_initializer_must_be_acyclic: true,

            ..Default::default()
        },
    }
}
