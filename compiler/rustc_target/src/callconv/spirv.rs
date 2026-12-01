use rustc_abi::{AddressSpace, CanonAbi, HasDataLayout, TyAbiInterface};

use crate::callconv::{ArgAbi, ComputeCallConv};

fn classify<'a, Ty, C>(cx: &C, arg: &mut ArgAbi<'a, Ty>)
where
    Ty: TyAbiInterface<'a, C> + Copy,
{
    if arg.layout.pass_indirectly_in_non_rustic_abis(cx)
        || (arg.layout.is_aggregate() && arg.layout.is_sized())
    {
        arg.make_indirect();
    } else if arg.layout.is_sized() && arg.layout.size.bits() < 32 {
        arg.extend_integer_width_to(32);
    }
}

/// Calling convention for non-kernel SPIR-V functions: aggregates are passed indirectly.
pub(crate) struct SpirvCallConv;

impl<'a, Ty, C> ComputeCallConv<'a, Ty, C> for SpirvCallConv
where
    Ty: TyAbiInterface<'a, C> + Copy,
    C: HasDataLayout,
{
    fn new(_cx: &C, _conv: CanonAbi, _c_variadic: bool) -> Self {
        Self
    }

    fn compute_ret_abi(&mut self, cx: &C, ret: &mut ArgAbi<'a, Ty>) {
        if !ret.is_ignore() {
            classify(cx, ret);
        }
    }

    fn compute_arg_abi(&mut self, cx: &C, arg: &mut ArgAbi<'a, Ty>, _is_vararg: bool) {
        if !arg.is_ignore() {
            classify(cx, arg);
        }
    }
}

/// Calling convention for SPIR-V kernels (`OpEntryPoint Kernel`). Scalars are passed directly;
/// everything else (e.g. the parameter tuple of an `#[offload_kernel]`) is passed by value as a
/// `byval` pointer to private memory, like clang does for SYCL kernel objects.
pub(crate) struct SpirvKernelCallConv;

impl<'a, Ty, C> ComputeCallConv<'a, Ty, C> for SpirvKernelCallConv
where
    Ty: TyAbiInterface<'a, C> + Copy,
    C: HasDataLayout,
{
    fn new(_cx: &C, _conv: CanonAbi, _c_variadic: bool) -> Self {
        Self
    }

    fn compute_ret_abi(&mut self, _cx: &C, ret: &mut ArgAbi<'a, Ty>) {
        if !ret.layout.is_unit() && !ret.layout.is_never() {
            panic!("Kernels should not return anything other than () or !");
        }
    }

    fn compute_arg_abi(&mut self, _cx: &C, arg: &mut ArgAbi<'a, Ty>, _is_vararg: bool) {
        if arg.is_ignore() {
            return;
        }
        if let super::PassMode::Direct(_) = arg.mode {
            return;
        }
        arg.pass_by_stack_offset(None);
        if let super::PassMode::Indirect { ref mut address_space, .. } = arg.mode {
            // `Function` storage class.
            *address_space = Some(AddressSpace::ZERO);
        }
    }
}
