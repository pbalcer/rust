use rustc_abi::{AddressSpace, BackendRepr, CanonAbi, HasDataLayout, Reg, TyAbiInterface};

use crate::callconv::{ArgAbi, ComputeCallConv, FnAbi, PassMode};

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

/// Calling convention for SPIR-V kernels (`OpEntryPoint Kernel`). Every argument (e.g. the
/// parameter tuple of an `#[offload_kernel]`, even if it is a single scalar) is passed by value as
/// a `byval` pointer to private memory, like clang does for SYCL kernel objects.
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
        arg.pass_by_stack_offset(None);
        if let super::PassMode::Indirect { ref mut address_space, .. } = arg.mode {
            // `Function` storage class.
            *address_space = Some(AddressSpace::ZERO);
        }
    }
}

/// Adjustments for the Rust ABI on SPIR-V: Intel's GPU compiler miscompiles `OpTypeBool`
/// parameters and results of (stack-)called functions, so `bool`s cross function boundaries as
/// `i8`. A scalar pair containing a `bool` is passed indirectly instead.
pub(crate) fn compute_rust_abi_info<'a, Ty, C>(_cx: &C, fn_abi: &mut FnAbi<'a, Ty>)
where
    Ty: TyAbiInterface<'a, C> + Copy,
    C: HasDataLayout,
{
    let fixup = |arg: &mut ArgAbi<'a, Ty>| match (&arg.mode, arg.layout.backend_repr) {
        (PassMode::Direct(_), BackendRepr::Scalar(s)) if s.is_bool() => arg.cast_to(Reg::i8()),
        (PassMode::Pair(..), BackendRepr::ScalarPair { a, b, .. }) if a.is_bool() || b.is_bool() => {
            arg.make_indirect()
        }
        _ => {}
    };
    if !fn_abi.ret.is_ignore() {
        fixup(&mut fn_abi.ret);
    }
    for arg in fn_abi.args.iter_mut() {
        if !arg.is_ignore() {
            fixup(arg);
        }
    }
}
