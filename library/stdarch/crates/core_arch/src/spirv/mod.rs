//! SPIR-V intrinsics
//!
//! These are the work-item and sub-group built-ins of SPIR-V compute kernels, as exposed by the
//! LLVM SPIR-V backend (`llvm.spv.*`). Indices and sizes are 32-bit, like in clang's `gpuintrin.h`.

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.spv.thread.id.i64"]
    safe fn global_invocation_id(dim: i32) -> i64;
    #[link_name = "llvm.spv.global.size.i64"]
    safe fn global_size(dim: i32) -> i64;
    #[link_name = "llvm.spv.thread.id.in.group.i64"]
    safe fn local_invocation_id(dim: i32) -> i64;
    #[link_name = "llvm.spv.workgroup.size.i64"]
    safe fn workgroup_size(dim: i32) -> i64;
    #[link_name = "llvm.spv.group.id.i64"]
    safe fn workgroup_id(dim: i32) -> i64;
    #[link_name = "llvm.spv.num.workgroups.i64"]
    safe fn num_workgroups(dim: i32) -> i64;
    #[link_name = "llvm.spv.subgroup.local.invocation.id"]
    safe fn subgroup_local_invocation_id_() -> i32;
    #[link_name = "llvm.spv.subgroup.size"]
    safe fn subgroup_size_() -> i32;
    #[link_name = "llvm.spv.subgroup.id"]
    safe fn subgroup_id_() -> i32;
    #[link_name = "llvm.spv.num.subgroups"]
    safe fn num_subgroups_() -> i32;
    #[link_name = "llvm.spv.wave.any"]
    safe fn subgroup_any_(predicate: bool) -> bool;
    #[link_name = "llvm.spv.group.memory.barrier.with.group.sync"]
    fn workgroup_barrier_();
}

macro_rules! xyz {
    ($($(#[$attr:meta])* $name:ident, $x:ident, $y:ident, $z:ident;)*) => {$(
        $(#[$attr])*
        #[inline]
        #[unstable(feature = "stdarch_spirv", issue = "none")]
        pub fn $x() -> u32 {
            $name(0) as u32
        }
        $(#[$attr])*
        #[inline]
        #[unstable(feature = "stdarch_spirv", issue = "none")]
        pub fn $y() -> u32 {
            $name(1) as u32
        }
        $(#[$attr])*
        #[inline]
        #[unstable(feature = "stdarch_spirv", issue = "none")]
        pub fn $z() -> u32 {
            $name(2) as u32
        }
    )*};
}

xyz! {
    /// The index of the work-item in the whole NDRange (`GlobalInvocationId`).
    global_invocation_id, global_invocation_id_x, global_invocation_id_y, global_invocation_id_z;
    /// The size of the whole NDRange, in work-items (`GlobalSize`).
    global_size, global_size_x, global_size_y, global_size_z;
    /// The index of the work-item in its work-group (`LocalInvocationId`).
    local_invocation_id, local_invocation_id_x, local_invocation_id_y, local_invocation_id_z;
    /// The size of the work-group, in work-items (`WorkgroupSize`).
    workgroup_size, workgroup_size_x, workgroup_size_y, workgroup_size_z;
    /// The index of the work-group (`WorkgroupId`).
    workgroup_id, workgroup_id_x, workgroup_id_y, workgroup_id_z;
    /// The number of work-groups (`NumWorkgroups`).
    num_workgroups, num_workgroups_x, num_workgroups_y, num_workgroups_z;
}

/// The index of the work-item in its sub-group (`SubgroupLocalInvocationId`).
#[inline]
#[unstable(feature = "stdarch_spirv", issue = "none")]
pub fn subgroup_local_invocation_id() -> u32 {
    subgroup_local_invocation_id_() as u32
}

/// The size of the sub-group, in work-items (`SubgroupSize`).
#[inline]
#[unstable(feature = "stdarch_spirv", issue = "none")]
pub fn subgroup_size() -> u32 {
    subgroup_size_() as u32
}

/// The index of the sub-group in its work-group (`SubgroupId`).
#[inline]
#[unstable(feature = "stdarch_spirv", issue = "none")]
pub fn subgroup_id() -> u32 {
    subgroup_id_() as u32
}

/// The number of sub-groups in the work-group (`NumSubgroups`).
#[inline]
#[unstable(feature = "stdarch_spirv", issue = "none")]
pub fn num_subgroups() -> u32 {
    num_subgroups_() as u32
}

/// Whether `predicate` holds for any active work-item of the sub-group
/// (`OpGroupNonUniformAny`). All active work-items of the sub-group must call it.
#[inline]
#[unstable(feature = "stdarch_spirv", issue = "none")]
pub fn subgroup_any(predicate: bool) -> bool {
    subgroup_any_(predicate)
}

/// Waits for all work-items of the work-group, and orders their work-group memory accesses
/// (`OpControlBarrier` with work-group scope).
///
/// # Safety
///
/// All work-items of the work-group must reach the same barrier.
#[inline]
#[unstable(feature = "stdarch_spirv", issue = "none")]
pub unsafe fn workgroup_barrier() {
    // SAFETY: the caller guarantees uniform control flow across the work-group.
    unsafe { workgroup_barrier_() }
}
