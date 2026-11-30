//! Host-side codegen for `core::intrinsics::offload`, on top of LLVM's liboffload (`ol*` API).
//!
//! For every kernel *call*, we emit direct liboffload calls that allocate device memory, copy the
//! arguments to the device, launch the kernel, copy mutable data back and free the device memory.
//! Finding the device and creating the context, program, queue and kernel handles is done by a
//! few `__rust_offload_*` helpers, which `LLVMRustOffloadWrapImages` links into the host module
//! together with the device image in the final (fat LTO) stage.

use std::ffi::CString;

use bitflags::Flags;
use llvm::Linkage::*;
use rustc_abi::{Align, HasDataLayout, Size};
use rustc_codegen_ssa::common::IntPredicate;
use rustc_codegen_ssa::mir::operand::{OperandRef, OperandValue};
use rustc_codegen_ssa::mir::place::PlaceValue;
use rustc_codegen_ssa::traits::{
    BaseTypeCodegenMethods, BuilderMethods, ConstCodegenMethods, ReturnSlot,
};
use rustc_middle::ty::offload_meta::{MappingFlags, OffloadMetadata, OffloadSize};
use rustc_span::bug;

use crate::attributes;
use crate::builder::Builder;
use crate::common::CodegenCx;
use crate::context::SimpleCx;
use crate::llvm::AttributePlace::Function;
use crate::llvm::{self, FunctionSignature, Linkage, Type, TypeKind, Value};

/// Maximum number of devices the runtime helpers track. Must match `RuntimeIR` in
/// `OffloadWrapper.cpp`.
const MAX_DEVICES: u64 = 64;

/// `ol_alloc_type_t::OL_ALLOC_TYPE_DEVICE`
const OL_ALLOC_TYPE_DEVICE: u64 = 1;

/// A declared runtime function together with its type.
#[derive(Copy, Clone)]
pub(crate) struct RtFn<'ll> {
    pub llfn: Value<'ll>,
    pub ty: FunctionSignature<'ll>,
}

impl<'ll> RtFn<'ll> {
    fn declare(cx: &CodegenCx<'ll, '_>, name: &str, args: &[Type<'ll>], ret: Type<'ll>) -> Self {
        let ty = cx.type_func(args, ret);
        let llfn = declare_offload_fn(cx, name, ty);
        let nounwind = llvm::AttributeKind::NoUnwind.create_attr(cx.llcx);
        attributes::apply_to_llfn(llfn, Function, &[nounwind]);
        RtFn { llfn, ty }
    }

    fn call<'tcx>(&self, builder: &mut Builder<'_, 'll, 'tcx>, args: &[Value<'ll>]) -> Value<'ll> {
        builder.call(self.ty, None, None, self.llfn, ReturnSlot::Direct, args, None, None)
    }
}

// LLVM kernel-independent declarations required for offloading.
pub(crate) struct OffloadGlobals<'ll> {
    /// `ptr __rust_offload_device(i32 id)`: per-device state `{ device, context, program, queue }`.
    pub device: RtFn<'ll>,
    /// `ptr __rust_offload_kernel(ptr state, ptr cache, ptr name)`: kernel symbol handle.
    pub kernel: RtFn<'ll>,
    /// `void __rust_offload_check(ol_result_t)`: aborts with the error details on failure.
    pub check: RtFn<'ll>,
    pub mem_alloc: RtFn<'ll>,
    pub mem_free: RtFn<'ll>,
    pub memcpy: RtFn<'ll>,
    pub launch_kernel: RtFn<'ll>,
    pub sync_queue: RtFn<'ll>,
}

impl<'ll> OffloadGlobals<'ll> {
    pub(crate) fn declare(cx: &CodegenCx<'ll, '_>) -> Self {
        let ptr = cx.type_ptr();
        let i32 = cx.type_i32();
        let size_t = cx.type_isize();
        let void = cx.type_void();
        OffloadGlobals {
            device: RtFn::declare(cx, "__rust_offload_device", &[i32], ptr),
            kernel: RtFn::declare(cx, "__rust_offload_kernel", &[ptr, ptr, ptr], ptr),
            check: RtFn::declare(cx, "__rust_offload_check", &[ptr], void),
            // ol_result_t olMemAlloc(ol_context_handle_t, ol_device_handle_t, ol_alloc_type_t,
            //                        size_t, void **)
            mem_alloc: RtFn::declare(cx, "olMemAlloc", &[ptr, ptr, i32, size_t, ptr], ptr),
            // ol_result_t olMemFree(ol_context_handle_t, void *)
            mem_free: RtFn::declare(cx, "olMemFree", &[ptr, ptr], ptr),
            // ol_result_t olMemcpy(ol_queue_handle_t, void *, ol_device_handle_t, const void *,
            //                      ol_device_handle_t, size_t)
            memcpy: RtFn::declare(cx, "olMemcpy", &[ptr, ptr, ptr, ptr, ptr, size_t], ptr),
            // ol_result_t olLaunchKernel(ol_queue_handle_t, ol_device_handle_t, ol_symbol_handle_t,
            //                            const ol_kernel_launch_size_args_t *,
            //                            const ol_kernel_launch_prop_t *, size_t NumArgs,
            //                            void **ArgPtrs, const size_t *ArgSizes)
            launch_kernel: RtFn::declare(
                cx,
                "olLaunchKernel",
                &[ptr, ptr, ptr, ptr, ptr, size_t, ptr, ptr],
                ptr,
            ),
            // ol_result_t olSyncQueue(ol_queue_handle_t)
            sync_queue: RtFn::declare(cx, "olSyncQueue", &[ptr], ptr),
        }
    }
}

/// Declares `i32 __rust_offload_num_devices()`, the number of devices that can run the embedded
/// device image.
pub(crate) fn declare_num_devices<'ll>(
    cx: &CodegenCx<'ll, '_>,
) -> (Value<'ll>, FunctionSignature<'ll>) {
    let f = RtFn::declare(cx, "__rust_offload_num_devices", &[], cx.type_i32());
    (f.llfn, f.ty)
}

pub(crate) struct OffloadKernelDims<'ll> {
    workgroup_dims: [Value<'ll>; 3],
    thread_dims: [Value<'ll>; 3],
}

impl<'ll> OffloadKernelDims<'ll> {
    pub(crate) fn from_operands<'tcx>(
        builder: &mut Builder<'_, 'll, 'tcx>,
        workgroup_op: &OperandRef<'tcx, llvm::Value<'ll>>,
        thread_op: &OperandRef<'tcx, llvm::Value<'ll>>,
    ) -> Self {
        fn load_3_u32<'ll>(
            builder: &mut Builder<'_, 'll, '_>,
            place: PlaceValue<Value<'ll>>,
        ) -> [Value<'ll>; 3] {
            let ty = builder.type_i32();
            let size = 4;
            let v0 = builder.load(ty, place.llval, place.align);
            let p1 = builder.inbounds_ptradd(place.llval, builder.const_usize(size));
            let v1 = builder.load(ty, p1, place.align.restrict_for_offset(Size::from_bytes(size)));
            let p2 = builder.inbounds_ptradd(place.llval, builder.const_usize(size * 2));
            let v2 =
                builder.load(ty, p2, place.align.restrict_for_offset(Size::from_bytes(size * 2)));
            [v0, v1, v2]
        }

        let OperandValue::Ref(place) = workgroup_op.val else {
            bug!("expected array operand by reference");
        };
        let workgroup_val = load_3_u32(builder, place);

        let OperandValue::Ref(place) = thread_op.val else {
            bug!("expected array operand by reference");
        };
        let thread_val = load_3_u32(builder, place);

        OffloadKernelDims { workgroup_dims: workgroup_val, thread_dims: thread_val }
    }
}

// Contains LLVM values needed to launch a single kernel.
#[derive(Copy, Clone)]
pub(crate) struct OffloadKernelGlobals<'ll> {
    /// NUL-terminated kernel symbol name.
    pub name: Value<'ll>,
    /// `[MAX_DEVICES x ptr]` cache of the kernel's symbol handle on each device.
    pub cache: Value<'ll>,
}

pub(crate) fn add_unnamed_global<'ll>(
    cx: &SimpleCx<'ll>,
    name: &str,
    initializer: llvm::Value<'ll>,
    l: Linkage,
) -> llvm::Value<'ll> {
    let llglobal = add_global(cx, name, initializer, l);
    llvm::LLVMSetUnnamedAddress(llglobal, llvm::UnnamedAddr::Global);
    llglobal
}

pub(crate) fn add_global<'ll>(
    cx: &SimpleCx<'ll>,
    name: &str,
    initializer: llvm::Value<'ll>,
    l: Linkage,
) -> llvm::Value<'ll> {
    let c_name = CString::new(name).unwrap();
    let llglobal: llvm::Value<'ll> = llvm::add_global(cx.llmod, cx.val_ty(initializer), &c_name);
    llvm::set_global_constant(llglobal, true);
    llvm::set_linkage(llglobal, l);
    llvm::set_initializer(llglobal, initializer);
    llglobal
}

// Declares the per-kernel globals: the symbol name used to look up the kernel in the device
// image, and a cache for its handles.
pub(crate) fn gen_define_handling<'ll>(
    cx: &CodegenCx<'ll, '_>,
    metadata: &[OffloadMetadata],
    symbol: String,
    _offload_globals: &OffloadGlobals<'ll>,
) -> OffloadKernelGlobals<'ll> {
    if let Some(entry) = cx.offload_kernel_cache.borrow().get(&symbol) {
        return *entry;
    }

    // Only the mapping types handled in `gen_call_handling` may show up here.
    let handled_mappings = MappingFlags::TO
        | MappingFlags::FROM
        | MappingFlags::TARGET_PARAM
        | MappingFlags::LITERAL
        | MappingFlags::IMPLICIT;
    for m in metadata {
        debug_assert!(!m.mode.contains_unknown_bits());
        debug_assert!(handled_mappings.contains(m.mode));
    }

    let c_name = CString::new(symbol.clone()).unwrap();
    let initializer = crate::common::bytes_in_context(cx.llcx, c_name.as_bytes_with_nul());
    let name =
        add_unnamed_global(cx, &format!(".offload.name.{symbol}"), initializer, PrivateLinkage);
    llvm::set_alignment(name, Align::ONE);

    // All codegen units must share one cache per kernel, so it can't be private.
    let cache_ty = cx.type_array(cx.type_ptr(), MAX_DEVICES);
    let c_cache = CString::new(format!(".offload.kernel.{symbol}")).unwrap();
    let cache = llvm::add_global(cx.llmod, cache_ty, &c_cache);
    llvm::set_linkage(cache, WeakAnyLinkage);
    llvm::set_visibility(cache, llvm::Visibility::Hidden);
    llvm::set_initializer(cache, cx.const_null(cache_ty));
    llvm::set_alignment(cache, Align::EIGHT);

    let result = OffloadKernelGlobals { name, cache };
    cx.offload_kernel_cache.borrow_mut().insert(symbol, result);
    result
}

fn declare_offload_fn<'ll>(
    cx: &CodegenCx<'ll, '_>,
    name: &str,
    ty: llvm::FunctionSignature<'ll>,
) -> llvm::Value<'ll> {
    crate::declare::declare_simple_fn(
        cx,
        name,
        llvm::CallConv::CCallConv,
        llvm::UnnamedAddr::No,
        llvm::Visibility::Default,
        ty,
    )
}

pub(crate) fn scalar_width<'ll>(cx: &SimpleCx<'ll>, ty: Type<'ll>) -> u64 {
    if let Some(float) = cx.float_type(ty) {
        float.size().bits()
    } else if let Some(width) = cx.int_width(ty) {
        width
    } else if cx.type_kind(ty) == TypeKind::Pointer {
        bug!("scalar_width doesn't support pointer type {ty:?}")
    } else {
        bug!("scalar_width was called on a non scalar type {ty:?}")
    }
}

fn get_runtime_size<'ll, 'tcx>(
    builder: &mut Builder<'_, 'll, 'tcx>,
    args: &[Value<'ll>],
    index: usize,
    meta: &OffloadMetadata,
) -> Value<'ll> {
    match meta.payload_size {
        OffloadSize::Slice { element_size } => {
            let length_idx = index + 1;
            let length = args[length_idx];
            let length_i64 = builder.intcast(length, builder.cx.type_i64(), false);
            builder.mul(length_i64, builder.cx.get_const_i64(element_size))
        }
        _ => bug!("unexpected offload size {:?}", meta.payload_size),
    }
}

// For each kernel *call*, we move the data to the device, launch the kernel, and move the data
// back:
// 0. Allocas for the kernel arguments, the device pointers and the launch size.
// 1. Look up the device state and the kernel handle.
// 2. Allocate device memory for every pointer argument, and copy it to the device unless the
//    pointee is only written by the kernel (FIXME(offload): we always copy for now).
// 3. Launch the kernel. Every argument is passed as an 8-byte value (the device side widens
//    scalars to i64, see `handle_offload` in `back/write.rs`).
// 4. Copy mutable data back, wait for the queue and free the device memory.
//
// If two consecutive kernels use the same memory, we still move it to the host and back to the
// device. Two arguments pointing to the same memory get separate device copies.
pub(crate) fn gen_call_handling<'ll, 'tcx>(
    builder: &mut Builder<'_, 'll, 'tcx>,
    offload_data: &OffloadKernelGlobals<'ll>,
    args: &[Value<'ll>],
    types: &[Type<'ll>],
    metadata: &[OffloadMetadata],
    offload_globals: &OffloadGlobals<'ll>,
    offload_dims: &OffloadKernelDims<'ll>,
    dyn_cache: Value<'ll>,
    device_id: Value<'ll>,
) {
    let cx = builder.cx;
    let g = offload_globals;
    let &OffloadKernelDims { workgroup_dims, thread_dims } = offload_dims;

    let num_args = types.len() as u64;
    let ptr_size = cx.data_layout().pointer_size();
    let ptr_align = cx.data_layout().pointer_align();
    let size_t = cx.type_isize();
    let nullptr = cx.const_null(cx.type_ptr());
    let bb = builder.llbb();

    // Step 0)
    unsafe {
        llvm::LLVMRustPositionBuilderPastAllocas(builder.llbuilder(), builder.llfn());
    }
    // One 8-byte slot per kernel argument, holding the value passed to the kernel.
    let arg_vals = builder.direct_alloca(Size::from_bytes(8 * num_args.max(1)), Align::EIGHT, ".offload_args");
    let arg_ptrs = builder.direct_alloca(ptr_size * num_args.max(1), ptr_align, ".offload_arg_ptrs");
    let arg_sizes = builder.direct_alloca(ptr_size * num_args.max(1), ptr_align, ".offload_arg_sizes");
    let dev_ptrs = builder.direct_alloca(ptr_size * num_args.max(1), ptr_align, ".offload_dev_ptrs");
    // ol_kernel_launch_size_args_t { size_t Dimensions; ol_dimensions_t NumGroups;
    //                                ol_dimensions_t GroupSize; size_t DynSharedMemory; }
    // with ol_dimensions_t { uint32_t x, y, z; }.
    let num_groups_off = ptr_size;
    let group_size_off = num_groups_off + Size::from_bytes(12);
    let dyn_shared_off = (group_size_off + Size::from_bytes(12)).align_to(ptr_align);
    let launch_size = builder.direct_alloca(dyn_shared_off + ptr_size, ptr_align, ".offload_launch");

    unsafe {
        llvm::LLVMPositionBuilderAtEnd(builder.llbuilder(), bb);
    }

    // Step 1)
    let state = g.device.call(builder, &[device_id]);
    let device = builder.load(cx.type_ptr(), state, ptr_align);
    let ctx_p = builder.inbounds_ptradd(state, cx.const_usize(ptr_size.bytes()));
    let context = builder.load(cx.type_ptr(), ctx_p, ptr_align);
    let queue_p = builder.inbounds_ptradd(state, cx.const_usize(3 * ptr_size.bytes()));
    let queue = builder.load(cx.type_ptr(), queue_p, ptr_align);
    let kernel = g.kernel.call(builder, &[state, offload_data.cache, offload_data.name]);

    // Step 2)
    // (index, host pointer, device pointer, size in bytes) of every pointer argument.
    let mut buffers = vec![];
    for (i, &v) in args.iter().enumerate() {
        let meta = &metadata[i];
        let slot = builder.inbounds_ptradd(arg_vals, cx.const_usize(8 * i as u64));
        let arg_ptr = builder.inbounds_ptradd(arg_ptrs, cx.const_usize(ptr_size.bytes() * i as u64));
        builder.store(slot, arg_ptr, ptr_align);
        let arg_size =
            builder.inbounds_ptradd(arg_sizes, cx.const_usize(ptr_size.bytes() * i as u64));
        builder.store(cx.const_usize(8), arg_size, ptr_align);

        let ty = cx.val_ty(v);
        match cx.type_kind(ty) {
            TypeKind::Pointer => {
                let size = match meta.payload_size {
                    OffloadSize::Static(sz) => cx.const_usize(sz),
                    _ => get_runtime_size(builder, args, i, meta),
                };
                let size = builder.intcast(size, size_t, false);
                // olMemAlloc rejects zero-sized allocations.
                let is_zero = builder.icmp(IntPredicate::IntEQ, size, cx.const_usize(0));
                let alloc_size = builder.select(is_zero, cx.const_usize(1), size);

                let dev_ptr_p =
                    builder.inbounds_ptradd(dev_ptrs, cx.const_usize(ptr_size.bytes() * i as u64));
                let alloc_type = cx.get_const_i32(OL_ALLOC_TYPE_DEVICE);
                let r = g.mem_alloc.call(builder, &[context, device, alloc_type, alloc_size, dev_ptr_p]);
                g.check.call(builder, &[r]);
                let dev_ptr = builder.load(cx.type_ptr(), dev_ptr_p, ptr_align);

                if meta.mode.contains(MappingFlags::TO) {
                    let r = g.memcpy.call(builder, &[queue, dev_ptr, device, v, nullptr, size]);
                    g.check.call(builder, &[r]);
                }
                builder.store(dev_ptr, slot, Align::EIGHT);
                buffers.push((i, v, dev_ptr, size));
            }
            TypeKind::Half | TypeKind::Float | TypeKind::Double | TypeKind::Integer => {
                // FIXME(Sa4dUs): check for `f128` support, latest NVIDIA cards support it
                let num_bits = scalar_width(cx, ty);
                let cast = builder.bitcast(v, cx.type_ix(num_bits));
                let value = builder.zext(cast, cx.type_i64());
                builder.store(value, slot, Align::EIGHT);
            }
            other => bug!("offload does not support {other:?}"),
        }
    }

    // Step 3)
    builder.store(cx.const_usize(3), launch_size, ptr_align);
    for (j, &dim) in workgroup_dims.iter().enumerate() {
        let p = builder.inbounds_ptradd(launch_size, cx.const_usize(num_groups_off.bytes() + 4 * j as u64));
        builder.store(dim, p, Align::FOUR);
    }
    for (j, &dim) in thread_dims.iter().enumerate() {
        let p = builder.inbounds_ptradd(launch_size, cx.const_usize(group_size_off.bytes() + 4 * j as u64));
        builder.store(dim, p, Align::FOUR);
    }
    let dyn_shared = builder.intcast(dyn_cache, size_t, false);
    let p = builder.inbounds_ptradd(launch_size, cx.const_usize(dyn_shared_off.bytes()));
    builder.store(dyn_shared, p, ptr_align);

    let r = g.launch_kernel.call(
        builder,
        &[queue, device, kernel, launch_size, nullptr, cx.const_usize(num_args), arg_ptrs, arg_sizes],
    );
    g.check.call(builder, &[r]);

    // Step 4)
    for &(i, host_ptr, dev_ptr, size) in &buffers {
        if metadata[i].mode.contains(MappingFlags::FROM) {
            let r = g.memcpy.call(builder, &[queue, host_ptr, nullptr, dev_ptr, device, size]);
            g.check.call(builder, &[r]);
        }
    }
    let r = g.sync_queue.call(builder, &[queue]);
    g.check.call(builder, &[r]);
    for &(_, _, dev_ptr, _) in &buffers {
        let r = g.mem_free.call(builder, &[context, dev_ptr]);
        g.check.call(builder, &[r]);
    }
}
