use rustc_abi::{CanonAbi, HasDataLayout, TyAbiInterface};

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

/// Calling convention for SPIR-V kernels (`OpEntryPoint Kernel`). Scalars and scalar pairs (e.g.
/// slices) are passed directly, one kernel parameter per scalar, which is how the host passes
/// them to the driver. Other aggregates are passed indirectly.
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
        match arg.mode {
            super::PassMode::Direct(_) | super::PassMode::Pair(..) => {}
            _ => arg.make_indirect(),
        }
    }
}
