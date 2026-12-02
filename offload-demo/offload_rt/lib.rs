//! A minimal offload runtime for `core::offload` kernels, on top of LLVM's liboffload.
//!
//! The compiler only provides the kernels: it embeds the device image in the binary and gives
//! every `#[offload_kernel]` a typed handle ([`kernel_of`]). Everything else lives here. The API
//! follows [oneapi-rs](https://github.com/oneapi-src/oneapi-rs): users create [`Queue`]s for
//! [`Device`]s, allocate USM memory through them, and launch kernels on them.
//!
//! ```ignore
//! let device = &Device::get_devices()?[0];
//! let queue = Queue::new(device)?;
//! let x = queue.alloc_shared::<f32>(N)?;
//! let mut y = queue.alloc_shared::<f32>(N)?;
//! launch_sync!(queue, NdRange::new([N], [256]), saxpy, 2.0f32, &x, &mut y)?;
//! ```
//!
//! [`launch_sync!`] and [`launch!`] are sugar for [`Queue::launch_sync`] and [`Queue::launch`],
//! which take the kernel handle and the arguments as a tuple:
//! `queue.launch_sync(range, kernel_of(saxpy), (2.0f32, &x, &mut y))`.
//!
//! A kernel takes its parameters as one tuple (see `#[offload_kernel]`). [`Queue::launch`] builds
//! that tuple from the arguments, which are converted with [`Arg`], and passes it to the device as
//! a single by-value argument, like SYCL passes kernel objects. The compiler checks that the host
//! and device agree on its layout.
#![feature(gpu_offload, auto_traits, negative_impls, rustc_attrs, freeze)]
#![cfg_attr(
    any(target_arch = "nvptx64", target_arch = "spirv"),
    feature(abi_gpu_kernel, gpu_intrinsics, restricted_std)
)]
#![allow(internal_features)]

use std::collections::HashMap;
use std::ffi::{CStr, c_void};
use std::future::{Future, IntoFuture};
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::marker::Freeze;
use std::ops::{Deref, DerefMut, Index};
use std::pin::Pin;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

pub use core::offload::{Kernel, kernel_of};

/// Launches a kernel with its arguments listed after it, and waits for it: sugar for [`Queue::launch_sync`].
///
/// ```ignore
/// launch_sync!(queue, NdRange::new([N], [256]), saxpy, 2.0f32, &x, &mut y)?;
/// // queue.launch_sync(NdRange::new([N], [256]), kernel_of(saxpy), (2.0f32, &x, &mut y))
/// ```
#[macro_export]
macro_rules! launch_sync {
    ($queue:expr, $range:expr, $kernel:expr $(, $arg:expr)* $(,)?) => {
        $queue.launch_sync($range, $crate::kernel_of($kernel), ($($arg,)*))
    };
}

/// Enqueues a kernel with its arguments listed after it: sugar for [`Queue::launch`], which is `unsafe`, so this
/// must be used in an `unsafe` block.
///
/// ```ignore
/// unsafe { launch!(queue, NdRange::new([N], [256]), saxpy, 2.0f32, &x, &mut y) }?.await?;
/// ```
#[macro_export]
macro_rules! launch {
    ($queue:expr, $range:expr, $kernel:expr $(, $arg:expr)* $(,)?) => {
        $queue.launch($range, $crate::kernel_of($kernel), ($($arg,)*))
    };
}

mod ffi {
    use std::ffi::{c_char, c_void};

    #[repr(C)]
    pub struct ErrorStruct {
        pub code: i32,
        pub details: *const c_char,
    }
    pub type OlResult = *const ErrorStruct;
    pub type Handle = *mut c_void;

    #[repr(C)]
    pub struct Dims {
        pub x: u32,
        pub y: u32,
        pub z: u32,
    }

    #[repr(C)]
    pub struct LaunchSize {
        pub dimensions: usize,
        pub num_groups: Dims,
        pub group_size: Dims,
        pub dyn_shared_memory: usize,
    }

    pub const DEVICE_INFO_TYPE: u32 = 0;
    pub const DEVICE_INFO_PRODUCT_NAME: u32 = 3;
    pub const DEVICE_INFO_SYSTEM_MEMORY_ACCESS: u32 = 46;
    pub const SYSTEM_MEMORY_ACCESS_READ_WRITE: u32 = 1;
    pub const DEVICE_TYPE_HOST: u32 = 4;
    pub const ALLOC_TYPE_DEVICE: u32 = 1;
    pub const ALLOC_TYPE_MANAGED: u32 = 2;
    pub const SYMBOL_KIND_KERNEL: u32 = 0;

    // The runtime is also compiled for the device (so that single-source programs type-check
    // there), where liboffload isn't linked.
    #[cfg_attr(not(any(target_arch = "nvptx64", target_arch = "spirv")), link(name = "LLVMOffload"))]
    unsafe extern "C" {
        pub fn olInit(args: *const c_void) -> OlResult;
        pub fn olShutDown() -> OlResult;
        pub fn olIterateDevices(
            cb: extern "C" fn(Handle, *mut c_void) -> bool,
            user: *mut c_void,
        ) -> OlResult;
        pub fn olGetDeviceInfo(dev: Handle, prop: u32, size: usize, val: *mut c_void) -> OlResult;
        pub fn olGetDeviceInfoSize(dev: Handle, prop: u32, size: *mut usize) -> OlResult;
        pub fn olIsValidBinary(
            dev: Handle,
            data: *const c_void,
            size: usize,
            valid: *mut bool,
        ) -> OlResult;
        pub fn olCreateContext(n: usize, devs: *const Handle, out: *mut Handle) -> OlResult;
        pub fn olDestroyContext(ctx: Handle) -> OlResult;
        pub fn olCreateProgram(
            ctx: Handle,
            dev: Handle,
            data: *const c_void,
            size: usize,
            out: *mut Handle,
        ) -> OlResult;
        pub fn olDestroyProgram(prog: Handle) -> OlResult;
        pub fn olCreateQueue(ctx: Handle, dev: Handle, out: *mut Handle) -> OlResult;
        pub fn olDestroyQueue(queue: Handle) -> OlResult;
        pub fn olSyncQueue(queue: Handle) -> OlResult;
        pub fn olCreateEvent(queue: Handle, flags: u32, out: *mut Handle) -> OlResult;
        pub fn olSyncEvent(event: Handle) -> OlResult;
        pub fn olDestroyEvent(event: Handle) -> OlResult;
        pub fn olLaunchHostFunction(
            queue: Handle,
            cb: extern "C" fn(*mut c_void),
            user: *mut c_void,
        ) -> OlResult;
        pub fn olGetSymbol(prog: Handle, name: *const c_char, kind: u32, out: *mut Handle)
        -> OlResult;
        pub fn olMemAlloc(
            ctx: Handle,
            dev: Handle,
            ty: u32,
            size: usize,
            out: *mut *mut c_void,
        ) -> OlResult;
        pub fn olMemAllocHost(ctx: Handle, dev: Handle, size: usize, out: *mut *mut c_void)
        -> OlResult;
        pub fn olMemFree(ctx: Handle, ptr: *mut c_void) -> OlResult;
        pub fn olMemcpy(
            queue: Handle,
            dst: *mut c_void,
            dst_dev: Handle,
            src: *const c_void,
            src_dev: Handle,
            size: usize,
        ) -> OlResult;
        pub fn olMemFill(
            queue: Handle,
            ptr: *mut c_void,
            pattern_size: usize,
            pattern: *const c_void,
            size: usize,
        ) -> OlResult;
        pub fn olLaunchKernel(
            queue: Handle,
            dev: Handle,
            kernel: Handle,
            size: *const LaunchSize,
            props: *const c_void,
            num_args: usize,
            arg_ptrs: *const *mut c_void,
            arg_sizes: *const usize,
        ) -> OlResult;
    }

    // Embedded by the compiler from `-Zoffload=Host=<device image>`.
    unsafe extern "C" {
        pub static __rust_offload_image_data: u8;
        pub static __rust_offload_image_size: u64;
    }
}

use ffi::Handle;

/// A liboffload error.
#[derive(Debug, Clone)]
pub struct Error {
    pub code: i32,
    pub message: String,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "offload error {}: {}", self.code, self.message)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn check(r: ffi::OlResult) -> Result<()> {
    if r.is_null() {
        return Ok(());
    }
    // SAFETY: a non-null `ol_result_t` points to a valid error struct.
    let (code, details) = unsafe { ((*r).code, (*r).details) };
    let message = if details.is_null() {
        String::new()
    } else {
        // SAFETY: `details` is a NUL-terminated string owned by liboffload.
        unsafe { CStr::from_ptr(details) }.to_string_lossy().into_owned()
    };
    Err(Error { code, message })
}

fn error(message: &str) -> Error {
    Error { code: -1, message: message.into() }
}

/// The device image embedded in this binary.
fn image() -> &'static [u8] {
    // SAFETY: the compiler defines both symbols for binaries built with `-Zoffload=Host`.
    unsafe {
        std::slice::from_raw_parts(
            &raw const ffi::__rust_offload_image_data,
            ffi::__rust_offload_image_size as usize,
        )
    }
}

/// Keeps liboffload initialized while any device is alive.
struct Library;

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: balances the `olInit` in `Device::get_devices`.
        let _ = check(unsafe { ffi::olShutDown() });
    }
}

struct DeviceImpl {
    handle: Handle,
    context: Handle,
    program: Handle,
    name: String,
    kernels: Mutex<HashMap<&'static CStr, usize>>,
    _library: Arc<Library>,
}

// SAFETY: liboffload handles may be used from any thread.
unsafe impl Send for DeviceImpl {}
unsafe impl Sync for DeviceImpl {}

impl Drop for DeviceImpl {
    fn drop(&mut self) {
        // SAFETY: the handles were created in `DeviceImpl::new` and are not used afterwards.
        unsafe {
            let _ = check(ffi::olDestroyProgram(self.program));
            let _ = check(ffi::olDestroyContext(self.context));
        }
    }
}

/// A device that can run the kernels of this binary, with its device image loaded.
#[derive(Clone)]
pub struct Device(Arc<DeviceImpl>);

impl Device {
    /// All devices that can run the kernels embedded in this binary.
    pub fn get_devices() -> Result<Vec<Device>> {
        // Device code using `std` (formatting, hash maps, ...) needs more than the default
        // per-thread stack of e.g. CUDA (1 KiB). liboffload reads this when it is initialized.
        if std::env::var_os("LIBOMPTARGET_STACK_SIZE").is_none() {
            // SAFETY: called before liboffload starts any threads; the demo is single-threaded
            // at this point. FIXME: a liboffload API to set device limits.
            unsafe { std::env::set_var("LIBOMPTARGET_STACK_SIZE", "8192") };
        }
        // SAFETY: plain liboffload calls; the callback only pushes to the vector it's given.
        unsafe {
            check(ffi::olInit(null()))?;
            let library = Arc::new(Library);
            let mut handles: Vec<Handle> = Vec::new();
            extern "C" fn collect(dev: Handle, user: *mut c_void) -> bool {
                // SAFETY: `user` is the `Vec` passed to `olIterateDevices` below.
                unsafe { (*user.cast::<Vec<Handle>>()).push(dev) };
                true
            }
            check(ffi::olIterateDevices(collect, (&raw mut handles).cast()))?;

            let image = image();
            let mut devices = Vec::new();
            for dev in handles {
                let mut ty = 0u32;
                check(ffi::olGetDeviceInfo(dev, ffi::DEVICE_INFO_TYPE, 4, (&raw mut ty).cast()))?;
                if ty == ffi::DEVICE_TYPE_HOST {
                    continue;
                }
                let mut valid = false;
                let r = ffi::olIsValidBinary(dev, image.as_ptr().cast(), image.len(), &mut valid);
                if !r.is_null() || !valid {
                    continue;
                }
                devices.push(Device(Arc::new(DeviceImpl::new(dev, image, library.clone())?)));
            }
            Ok(devices)
        }
    }

    /// The product name of the device.
    pub fn name(&self) -> &str {
        &self.0.name
    }

    /// Whether kernels on this device can read and write the host's ordinary memory (system
    /// allocations: the heap and stacks), e.g. through HMM or ATS on NVIDIA GPUs.
    pub fn can_access_host_memory(&self) -> bool {
        let mut flags = 0u32;
        // SAFETY: plain liboffload call on a valid device handle.
        let r = unsafe {
            ffi::olGetDeviceInfo(
                self.0.handle,
                ffi::DEVICE_INFO_SYSTEM_MEMORY_ACCESS,
                size_of::<u32>(),
                (&raw mut flags).cast(),
            )
        };
        r.is_null() && flags & ffi::SYSTEM_MEMORY_ACCESS_READ_WRITE != 0
    }
}

impl DeviceImpl {
    fn new(handle: Handle, image: &[u8], library: Arc<Library>) -> Result<DeviceImpl> {
        let (mut context, mut program) = (null_mut(), null_mut());
        // SAFETY: plain liboffload calls on a valid device handle.
        unsafe {
            let mut size = 0;
            check(ffi::olGetDeviceInfoSize(handle, ffi::DEVICE_INFO_PRODUCT_NAME, &mut size))?;
            let mut name = vec![0u8; size];
            check(ffi::olGetDeviceInfo(
                handle,
                ffi::DEVICE_INFO_PRODUCT_NAME,
                size,
                name.as_mut_ptr().cast(),
            ))?;
            let name = CStr::from_bytes_until_nul(&name)
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            check(ffi::olCreateContext(1, &handle, &mut context))?;
            check(ffi::olCreateProgram(
                context,
                handle,
                image.as_ptr().cast(),
                image.len(),
                &mut program,
            ))?;
            Ok(DeviceImpl {
                handle,
                context,
                program,
                name,
                kernels: Mutex::default(),
                _library: library,
            })
        }
    }

    fn kernel(&self, name: &'static CStr) -> Result<Handle> {
        let mut kernels = self.kernels.lock().unwrap();
        if let Some(&k) = kernels.get(name) {
            return Ok(k as Handle);
        }
        let mut k = null_mut();
        // SAFETY: `program` is valid and `name` NUL-terminated.
        check(unsafe {
            ffi::olGetSymbol(self.program, name.as_ptr(), ffi::SYMBOL_KIND_KERNEL, &mut k)
        })?;
        kernels.insert(name, k as usize);
        Ok(k)
    }
}

/// The work-items of a launch: `global` work-items in each dimension, split into work-groups of
/// `local` work-items.
#[derive(Clone, Copy, Debug)]
pub struct NdRange<const D: usize> {
    global: [u32; D],
    local: [u32; D],
}

impl<const D: usize> NdRange<D> {
    pub fn new(global: [u32; D], local: [u32; D]) -> Self {
        const { assert!(D >= 1 && D <= 3, "NdRange has 1 to 3 dimensions") };
        NdRange { global, local }
    }

    fn launch_size(&self) -> Result<ffi::LaunchSize> {
        let (mut groups, mut size) = ([1u32; 3], [1u32; 3]);
        for d in 0..D {
            if self.local[d] == 0 || self.global[d] % self.local[d] != 0 {
                return Err(error("the global size must be a multiple of the local size"));
            }
            groups[d] = self.global[d] / self.local[d];
            size[d] = self.local[d];
        }
        Ok(ffi::LaunchSize {
            dimensions: D,
            num_groups: ffi::Dims { x: groups[0], y: groups[1], z: groups[2] },
            group_size: ffi::Dims { x: size[0], y: size[1], z: size[2] },
            dyn_shared_memory: 0,
        })
    }
}

/// An in-order queue of work for a device.
pub struct Queue {
    device: Device,
    handle: Handle,
}

// SAFETY: liboffload queues may be used from any thread.
unsafe impl Send for Queue {}
unsafe impl Sync for Queue {}

impl Queue {
    pub fn new(device: &Device) -> Result<Queue> {
        let mut handle = null_mut();
        // SAFETY: plain liboffload call.
        check(unsafe { ffi::olCreateQueue(device.0.context, device.0.handle, &mut handle) })?;
        Ok(Queue { device: device.clone(), handle })
    }

    pub fn get_device(&self) -> &Device {
        &self.device
    }

    /// Waits for all work in the queue.
    pub fn wait(&self) -> Result<()> {
        // SAFETY: plain liboffload call.
        check(unsafe { ffi::olSyncQueue(self.handle) })
    }

    fn alloc<T: Copy, K: UsmKind>(&self, len: usize) -> Result<UsmBox<T, K>> {
        let dev = &self.device.0;
        let size = (len * size_of::<T>()).max(1); // liboffload rejects zero-sized allocations
        let mut ptr = null_mut();
        // SAFETY: plain liboffload calls.
        unsafe {
            check(match K::ALLOC_TYPE {
                None => ffi::olMemAllocHost(dev.context, dev.handle, size, &mut ptr),
                Some(ty) => ffi::olMemAlloc(dev.context, dev.handle, ty, size, &mut ptr),
            })?;
            // Zero the memory, so the box always holds valid `T`s for plain-data `T`.
            // FIXME: liboffload's `olMemFill` crashes without a queue, although it's optional.
            let zero = 0u8;
            check(ffi::olMemFill(self.handle, ptr, 1, (&raw const zero).cast(), size))?;
            check(ffi::olSyncQueue(self.handle))?;
        }
        Ok(UsmBox { ptr: ptr.cast(), len, device: self.device.clone(), _kind: PhantomData })
    }

    /// Allocates `len` zeroed elements in device memory, not accessible from the host.
    pub fn alloc_device<T: Copy>(&self, len: usize) -> Result<DeviceUsmBox<T>> {
        self.alloc(len)
    }

    /// Allocates `len` zeroed elements in host memory accessible by the device.
    pub fn alloc_host<T: Copy>(&self, len: usize) -> Result<HostUsmBox<T>> {
        self.alloc(len)
    }

    /// Allocates `len` zeroed elements in memory shared (migrated) between host and device.
    pub fn alloc_shared<T: Copy>(&self, len: usize) -> Result<SharedUsmBox<T>> {
        self.alloc(len)
    }

    /// Copies `src` to `dst`, which must have the same length.
    pub fn copy<T: Copy, A: UsmKind, B: UsmKind>(
        &self,
        src: &UsmBox<T, A>,
        dst: &mut UsmBox<T, B>,
    ) -> Result<Event> {
        assert_eq!(src.len, dst.len, "source and destination lengths differ");
        let dev = self.device.0.handle;
        // SAFETY: both boxes are allocated for `len` elements on this queue's device.
        check(unsafe {
            ffi::olMemcpy(
                self.handle,
                dst.ptr.cast(),
                dev,
                src.ptr.cast(),
                dev,
                src.len * size_of::<T>(),
            )
        })?;
        self.event()
    }

    fn event(&self) -> Result<Event> {
        let mut handle = null_mut();
        // SAFETY: plain liboffload call.
        check(unsafe { ffi::olCreateEvent(self.handle, 0, &mut handle) })?;
        Ok(Event { handle, queue: self.handle })
    }

    /// Enqueues `kernel` on the work-items of `range`, with the parameters built from `args`.
    ///
    /// # Safety
    ///
    /// Memory the arguments refer to must stay alive, and must not be accessed in a way that
    /// conflicts with the kernel, until the returned event has completed. [`Queue::launch_sync`]
    /// is the safe, blocking alternative.
    pub unsafe fn launch<const D: usize, P, A: Args<P>>(
        &self,
        range: NdRange<D>,
        kernel: Kernel<P>,
        args: A,
    ) -> Result<Event> {
        let mut params = MaybeUninit::<P>::uninit();
        args.write(self, params.as_mut_ptr())?;
        // SAFETY: `args.write` initialized the parameters; the caller upholds the rest.
        unsafe { self.launch_raw(range, kernel.name(), params.as_mut_ptr().cast(), size_of::<P>()) }
    }

    /// Enqueues `kernel` with an already built parameter tuple.
    ///
    /// # Safety
    ///
    /// As for [`Queue::launch`], and `params` must be valid on the device.
    unsafe fn launch_params<const D: usize, P>(
        &self,
        range: NdRange<D>,
        kernel: Kernel<P>,
        params: P,
    ) -> Result<Event> {
        let mut params = MaybeUninit::new(params);
        // SAFETY: forwarded to the caller; `params` is initialized.
        unsafe { self.launch_raw(range, kernel.name(), params.as_mut_ptr().cast(), size_of::<P>()) }
    }

    /// # Safety
    ///
    /// `params` points to the kernel's parameter tuple of `size` bytes, valid on the device.
    unsafe fn launch_raw<const D: usize>(
        &self,
        range: NdRange<D>,
        name: &'static CStr,
        params: *mut c_void,
        size: usize,
    ) -> Result<Event> {
        let dev = &self.device.0;
        let k = dev.kernel(name)?;
        let launch_size = range.launch_size()?;
        // The parameter tuple is the kernel's only argument (none if it is empty).
        let mut arg = params;
        let num_args = if size == 0 { 0 } else { 1 };
        // SAFETY: liboffload copies the argument before returning.
        check(unsafe {
            ffi::olLaunchKernel(
                self.handle,
                dev.handle,
                k,
                &launch_size,
                null(),
                num_args,
                &mut arg,
                &size,
            )
        })?;
        self.event()
    }


    /// Launches `kernel` like [`Queue::launch`] and waits for it.
    pub fn launch_sync<const D: usize, P, A: Args<P>>(
        &self,
        range: NdRange<D>,
        kernel: Kernel<P>,
        args: A,
    ) -> Result<()> {
        // SAFETY: the arguments' borrows outlive the launch, since we wait for it here.
        unsafe { self.launch(range, kernel, args) }?.wait()
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        // SAFETY: the queue is not used afterwards.
        unsafe {
            let _ = check(ffi::olSyncQueue(self.handle));
            let _ = check(ffi::olDestroyQueue(self.handle));
        }
    }
}

/// The completion of work enqueued on a [`Queue`]. Wait for it with [`Event::wait`], or `.await`
/// it.
pub struct Event {
    handle: Handle,
    queue: Handle,
}

// SAFETY: liboffload events may be used from any thread.
unsafe impl Send for Event {}

impl Event {
    pub fn wait(self) -> Result<()> {
        // SAFETY: plain liboffload call.
        check(unsafe { ffi::olSyncEvent(self.handle) })
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: the event is not used afterwards.
        let _ = check(unsafe { ffi::olDestroyEvent(self.handle) });
    }
}

#[derive(Default)]
struct Wake {
    done: AtomicBool,
    waker: Mutex<Option<Waker>>,
    /// The result, if the event was waited for on a helper thread.
    result: Mutex<Option<Result<()>>>,
}

impl Wake {
    fn complete(&self) {
        self.done.store(true, Ordering::Release);
        if let Some(w) = self.waker.lock().unwrap().take() {
            w.wake();
        }
    }
}

extern "C" fn wake(user: *mut c_void) {
    // SAFETY: `user` is the `Arc<Wake>` leaked in `EventFuture::poll`.
    unsafe { Arc::from_raw(user.cast::<Wake>()) }.complete();
}

/// Completes when the event's work has finished.
pub struct EventFuture {
    event: Option<Event>,
    wake: Option<Arc<Wake>>,
}

impl Future for EventFuture {
    type Output = Result<()>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<()>> {
        let this = &mut *self;
        if this.wake.is_none() {
            let wake = Arc::new(Wake::default());
            *wake.waker.lock().unwrap() = Some(cx.waker().clone());
            // The queue is in order: a host function enqueued now runs once the event's work
            // (and everything before it) has finished.
            let user = Arc::into_raw(wake.clone()) as *mut c_void;
            let queue = this.event.as_ref().unwrap().queue;
            // SAFETY: `wake` takes back the reference leaked here.
            if check(unsafe { ffi::olLaunchHostFunction(queue, self::wake, user) }).is_err() {
                // SAFETY: the callback won't run, so reclaim its reference.
                drop(unsafe { Arc::from_raw(user.cast::<Wake>()) });
                // Not every driver supports host functions: wait on a helper thread instead.
                let event = this.event.take().unwrap();
                let w = wake.clone();
                std::thread::spawn(move || {
                    *w.result.lock().unwrap() = Some(event.wait());
                    w.complete();
                });
            }
            this.wake = Some(wake);
        }
        let wake = this.wake.as_ref().unwrap();
        if !wake.done.load(Ordering::Acquire) {
            *wake.waker.lock().unwrap() = Some(cx.waker().clone());
            if !wake.done.load(Ordering::Acquire) {
                return Poll::Pending;
            }
        }
        match this.event.take() {
            Some(event) => Poll::Ready(event.wait()),
            None => Poll::Ready(wake.result.lock().unwrap().take().unwrap_or(Ok(()))),
        }
    }
}

impl IntoFuture for Event {
    type Output = Result<()>;
    type IntoFuture = EventFuture;

    fn into_future(self) -> EventFuture {
        EventFuture { event: Some(self), wake: None }
    }
}

/// The kind of a [`UsmBox`] allocation.
pub trait UsmKind: sealed::Sealed {
    #[doc(hidden)]
    const ALLOC_TYPE: Option<u32>;
}

/// Memory accessible from the host, so [`UsmBox`]es of it dereference to slices.
pub trait HostAccessible: UsmKind {}

mod sealed {
    pub trait Sealed {}
}

/// Device memory.
pub enum DeviceMem {}
/// Host memory accessible by the device.
pub enum HostMem {}
/// Memory shared between the host and the device.
pub enum SharedMem {}

impl sealed::Sealed for DeviceMem {}
impl sealed::Sealed for HostMem {}
impl sealed::Sealed for SharedMem {}
impl UsmKind for DeviceMem {
    const ALLOC_TYPE: Option<u32> = Some(ffi::ALLOC_TYPE_DEVICE);
}
impl UsmKind for HostMem {
    const ALLOC_TYPE: Option<u32> = None;
}
impl UsmKind for SharedMem {
    const ALLOC_TYPE: Option<u32> = Some(ffi::ALLOC_TYPE_MANAGED);
}
impl HostAccessible for HostMem {}
impl HostAccessible for SharedMem {}

/// `len` elements of `T` in USM memory of kind `K`.
pub struct UsmBox<T, K: UsmKind> {
    ptr: *mut T,
    len: usize,
    device: Device,
    _kind: PhantomData<(T, K)>,
}

pub type DeviceUsmBox<T> = UsmBox<T, DeviceMem>;
pub type HostUsmBox<T> = UsmBox<T, HostMem>;
pub type SharedUsmBox<T> = UsmBox<T, SharedMem>;

// SAFETY: like `Box<[T]>`.
unsafe impl<T: Send, K: UsmKind> Send for UsmBox<T, K> {}
unsafe impl<T: Sync, K: UsmKind> Sync for UsmBox<T, K> {}

impl<T, K: UsmKind> UsmBox<T, K> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn check_queue(&self, queue: &Queue) -> Result<()> {
        if Arc::ptr_eq(&self.device.0, &queue.device.0) {
            Ok(())
        } else {
            Err(error("a USM box of another device was passed to a kernel"))
        }
    }
}

impl<T, K: HostAccessible> Deref for UsmBox<T, K> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: host-accessible, initialized (zeroed or written) memory of `len` elements.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl<T, K: HostAccessible> DerefMut for UsmBox<T, K> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as in `deref`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl<T, K: UsmKind> Drop for UsmBox<T, K> {
    fn drop(&mut self) {
        // SAFETY: allocated in this device's context.
        let _ = check(unsafe { ffi::olMemFree(self.device.0.context, self.ptr.cast()) });
    }
}

/// A value that can be passed for a kernel parameter of type `P`.
///
/// # Safety
///
/// `write` must initialize `*dst` with a `P` the kernel can use on the device: scalars as is, and
/// pointers into memory of the queue's device.
pub unsafe trait Arg<P> {
    fn write(self, queue: &Queue, dst: *mut P) -> Result<()>;
}

macro_rules! scalar_args {
    ($($t:ty),*) => {$(
        unsafe impl Arg<$t> for $t {
            fn write(self, _: &Queue, dst: *mut $t) -> Result<()> {
                // SAFETY: `dst` is valid for writes.
                unsafe { dst.write(self) };
                Ok(())
            }
        }
    )*};
}

scalar_args!(u8, u16, u32, u64, usize, i8, i16, i32, i64, isize, bool, f32, f64);

/// Writes `v` into `*dst`, which has the same layout as `V`.
unsafe fn write_as<P, V>(dst: *mut P, v: V) {
    assert!(size_of::<P>() == size_of::<V>() && align_of::<P>() == align_of::<V>());
    // SAFETY: `dst` is valid for writes of a `P`, laid out like a `V`.
    unsafe { dst.cast::<V>().write(v) }
}

// Kernel parameters only ever receive raw pointers (or the raw parts of a slice) into USM memory;
// no host reference to device memory is created.
macro_rules! usm_args {
    ($($p:ty, $box:ty => |$b:ident| $v:expr;)*) => {$(
        unsafe impl<'p, T, K: UsmKind> Arg<$p> for $box {
            fn write(self, queue: &Queue, dst: *mut $p) -> Result<()> {
                let $b = self;
                $b.check_queue(queue)?;
                // SAFETY: `$p` has the same layout as the raw pointer written into it.
                unsafe { write_as(dst, $v) };
                Ok(())
            }
        }
    )*};
}

usm_args! {
    *const T, &UsmBox<T, K> => |b| b.ptr.cast_const();
    *mut T, &mut UsmBox<T, K> => |b| b.ptr;
    &'p [T], &UsmBox<T, K> => |b| std::ptr::slice_from_raw_parts(b.ptr, b.len);
    &'p mut [T], &mut UsmBox<T, K> => |b| std::ptr::slice_from_raw_parts_mut(b.ptr, b.len);
}

unsafe impl<T, K: UsmKind, const N: usize> Arg<*const [T; N]> for &UsmBox<T, K> {
    fn write(self, queue: &Queue, dst: *mut *const [T; N]) -> Result<()> {
        self.check_queue(queue)?;
        if self.len != N {
            return Err(error("USM box length doesn't match the kernel parameter"));
        }
        // SAFETY: `dst` is valid for writes.
        unsafe { dst.write(self.ptr.cast()) };
        Ok(())
    }
}

unsafe impl<T, K: UsmKind, const N: usize> Arg<*mut [T; N]> for &mut UsmBox<T, K> {
    fn write(self, queue: &Queue, dst: *mut *mut [T; N]) -> Result<()> {
        <&UsmBox<T, K> as Arg<*const [T; N]>>::write(self, queue, dst.cast())
    }
}

/// A tuple of [`Arg`]s for the kernel parameter tuple `P`.
///
/// # Safety
///
/// See [`Arg`].
pub unsafe trait Args<P> {
    fn write(self, queue: &Queue, dst: *mut P) -> Result<()>;
}

macro_rules! tuple_args {
    ($($p:ident $a:ident $i:tt),*) => {
        unsafe impl<$($p, $a: Arg<$p>),*> Args<($($p,)*)> for ($($a,)*) {
            #[allow(non_snake_case, unused_variables)]
            fn write(self, queue: &Queue, dst: *mut ($($p,)*)) -> Result<()> {
                let ($($a,)*) = self;
                // SAFETY: projecting fields of the (uninitialized) tuple, without references.
                $($a.write(queue, unsafe { &raw mut (*dst).$i })?;)*
                Ok(())
            }
        }
    };
}

tuple_args!();
tuple_args!(P0 A0 0);
tuple_args!(P0 A0 0, P1 A1 1);
tuple_args!(P0 A0 0, P1 A1 1, P2 A2 2);
tuple_args!(P0 A0 0, P1 A1 1, P2 A2 2, P3 A3 3);
tuple_args!(P0 A0 0, P1 A1 1, P2 A2 2, P3 A3 3, P4 A4 4);
tuple_args!(P0 A0 0, P1 A1 1, P2 A2 2, P3 A3 3, P4 A4 4, P5 A5 5);
tuple_args!(P0 A0 0, P1 A1 1, P2 A2 2, P3 A3 3, P4 A4 4, P5 A5 5, P6 A6 6);
tuple_args!(P0 A0 0, P1 A1 1, P2 A2 2, P3 A3 3, P4 A4 4, P5 A5 5, P6 A6 6, P7 A7 7);

// Closure kernels.

/// Values a kernel may receive: no references or pointers to host memory (and so no `Box`, `Vec`
/// or `String` either). A closure is `DeviceSend` if everything it captures is, so closures passed
/// to [`Scope::for_each`] must be `move` closures over scalars and the scope's handles.
///
/// # Safety
///
/// Implement it only for types whose values stay valid when copied to the device.
pub unsafe auto trait DeviceSend {}

impl<T: ?Sized> !DeviceSend for &T {}
impl<T: ?Sized> !DeviceSend for &mut T {}
impl<T: ?Sized> !DeviceSend for *const T {}
impl<T: ?Sized> !DeviceSend for *mut T {}

/// An invariant lifetime: the brand that ties handles to the [`Scope`] that made them.
type Brand<'scope> = PhantomData<fn(&'scope ()) -> &'scope ()>;

/// Launches closure kernels on one queue, and makes the handles they may capture. See
/// [`Queue::scope`].
///
/// Handles ([`DeviceSlice`], [`HostShared`]) are checked against the scope's device when they are
/// made, and are branded with the scope's lifetime: they cannot leave the scope, nor be sent to
/// another thread, and there is at most one scope per thread, so a kernel only ever gets handles
/// checked for its own device.
pub struct Scope<'scope, 'env: 'scope> {
    queue: &'env Queue,
    _brand: Brand<'scope>,
    _env: PhantomData<&'env mut &'env ()>,
    // Not `Send` or `Sync`: another thread could otherwise make handles of this scope inside a
    // scope of its own.
    _not_send: PhantomData<*const ()>,
}

thread_local! {
    static IN_SCOPE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl Queue {
    /// Runs `f` with a [`Scope`] for launching closure kernels on this queue:
    ///
    /// ```ignore
    /// queue.scope(|s| {
    ///     let xs = s.view(&x)?;
    ///     s.for_each_mut(&mut y, move |i, yi| *yi = a * xs[i] + *yi)
    /// })?;
    /// ```
    ///
    /// Launches in a scope don't block: they return an [`Event`], which may be waited on. The
    /// scope itself waits for all of them before it returns (also if `f` fails or panics), and
    /// only then releases the data the launches borrowed.
    ///
    /// Scopes cannot be nested: opening one while another one is open on the same thread fails.
    pub fn scope<'env, R>(
        &'env self,
        f: impl for<'scope> FnOnce(&'scope Scope<'scope, 'env>) -> Result<R>,
    ) -> Result<R> {
        if IN_SCOPE.replace(true) {
            return Err(error("offload scopes cannot be nested"));
        }
        // Waits for the queue and leaves the scope, also when unwinding.
        struct Exit<'q>(&'q Queue);
        impl Drop for Exit<'_> {
            fn drop(&mut self) {
                let _ = self.0.wait();
                IN_SCOPE.set(false);
            }
        }
        let _exit = Exit(self);
        let scope =
            Scope { queue: self, _brand: PhantomData, _env: PhantomData, _not_send: PhantomData };
        let result = f(&scope);
        let waited = self.wait();
        result.and_then(|r| waited.map(|()| r))
    }
}

impl<'scope, 'env> Scope<'scope, 'env> {
    /// A read-only view of the USM box `b` for kernel closures. Fails if `b` belongs to another
    /// device than the scope's queue.
    pub fn view<T, K: UsmKind>(&self, b: &'scope UsmBox<T, K>) -> Result<DeviceSlice<'scope, T>> {
        b.check_queue(self.queue)?;
        Ok(DeviceSlice { ptr: b.ptr, len: b.len, _borrow: PhantomData, _brand: PhantomData })
    }

    /// A handle through which [`Scope::for_each_mut`] launches write the USM box `b`; it borrows
    /// `b` exclusively for the rest of the scope. Fails if `b` belongs to another device than the
    /// scope's queue.
    pub fn view_mut<T, K: UsmKind>(
        &self,
        b: &'scope mut UsmBox<T, K>,
    ) -> Result<DeviceSliceMut<'scope, T>> {
        b.check_queue(self.queue)?;
        Ok(DeviceSliceMut { ptr: b.ptr, len: b.len, _borrow: PhantomData, _brand: PhantomData })
    }

    /// Waits for everything launched on the scope's queue so far.
    pub fn wait(&self) -> Result<()> {
        self.queue.wait()
    }

    /// Lets kernel closures read the host data `v` (on the heap or the stack) in place. Fails if
    /// the device cannot access the host's memory ([`Device::can_access_host_memory`]). `v` must
    /// not have interior mutability: device atomics on host memory may not be supported even
    /// where loads and stores are.
    pub fn share<T: ?Sized + Freeze>(&self, v: &'scope T) -> Result<HostShared<'scope, T>> {
        if !self.queue.device.can_access_host_memory() {
            return Err(error("the device cannot access host memory"));
        }
        Ok(HostShared { r: v, _brand: PhantomData })
    }

    /// Launches the `move` closure `f(i)` on the device for every `i` in `0..n`, after the work
    /// launched before it, and returns without waiting.
    ///
    /// `f` may only capture values that are valid on the device ([`DeviceSend`]): scalars and the
    /// scope's read-only handles, but no references or pointers to host memory. Its body is
    /// compiled for the device, so the crate must also be compiled for it (single source), and
    /// may use `std`.
    pub fn for_each<F: Fn(usize) + DeviceSend>(&self, n: usize, f: F) -> Result<Event> {
        // SAFETY: `f` only holds device-valid values whose memory is borrowed for the scope, which
        // waits for the launch before it ends.
        unsafe { self.queue.launch_params(range_for(n)?, for_each_kernel::<F>(), (f, n)) }
    }

    /// Launches the `move` closure `f(i, &mut s[i])` on the device for every element of `s`, after
    /// the work launched before it, and returns without waiting. Each work-item gets exclusive
    /// access to its element. See [`Scope::for_each`] for what `f` may capture.
    pub fn for_each_mut<T, F: Fn(usize, &mut T) + DeviceSend>(
        &self,
        s: DeviceSliceMut<'scope, T>,
        f: F,
    ) -> Result<Event> {
        let params = (f, s.ptr, s.len);
        // SAFETY: `s` borrows its memory exclusively for the scope, which waits for the launch;
        // launches on the queue run in order, and every work-item only accesses its own element.
        unsafe { self.queue.launch_params(range_for(s.len)?, for_each_mut_kernel::<T, F>(), params) }
    }
}

/// A read-only view of USM memory, which kernel closures may capture (see [`Scope::view`]).
pub struct DeviceSlice<'scope, T> {
    ptr: *const T,
    len: usize,
    _borrow: PhantomData<&'scope [T]>,
    _brand: Brand<'scope>,
}

impl<T> Clone for DeviceSlice<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for DeviceSlice<'_, T> {}

// SAFETY: made by `Scope::view`, which checked that the memory belongs to the scope's device; the
// brand keeps the view in that scope.
unsafe impl<T: DeviceSend> DeviceSend for DeviceSlice<'_, T> {}

impl<T> DeviceSlice<'_, T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn get(&self, i: usize) -> Option<&T> {
        // SAFETY: in bounds of the USM allocation the view borrows.
        (i < self.len).then(|| unsafe { &*self.ptr.add(i) })
    }
}

impl<T> Index<usize> for DeviceSlice<'_, T> {
    type Output = T;

    fn index(&self, i: usize) -> &T {
        self.get(i).expect("DeviceSlice index out of bounds")
    }
}

/// The target of [`Scope::for_each_mut`] launches (see [`Scope::view_mut`]). It is not
/// [`DeviceSend`], so closures cannot capture it: only `for_each_mut` writes through it, one element
/// per work-item.
pub struct DeviceSliceMut<'scope, T> {
    ptr: *mut T,
    len: usize,
    _borrow: PhantomData<&'scope mut [T]>,
    _brand: Brand<'scope>,
}

impl<T> Clone for DeviceSliceMut<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for DeviceSliceMut<'_, T> {}

impl<T> DeviceSliceMut<'_, T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Host data that kernel closures may read in place (see [`Scope::share`]).
pub struct HostShared<'scope, T: ?Sized> {
    r: &'scope T,
    _brand: Brand<'scope>,
}

impl<T: ?Sized> Clone for HostShared<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: ?Sized> Copy for HostShared<'_, T> {}

// SAFETY: made by `Scope::share`, which checked that the scope's device can access host memory;
// the brand keeps the handle in that scope, and `T: Freeze` rules out writes through it.
unsafe impl<T: ?Sized + Freeze> DeviceSend for HostShared<'_, T> {}

impl<T: ?Sized> Deref for HostShared<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        self.r
    }
}

/// 1-D launch of at least `n` work-items, in work-groups of 256.
fn range_for(n: usize) -> Result<NdRange<1>> {
    const GROUP: usize = 256;
    let global = n.max(1).div_ceil(GROUP) * GROUP;
    let global = u32::try_from(global).map_err(|_| error("too many work-items for one launch"))?;
    Ok(NdRange::new([global], [GROUP as u32]))
}

// The generic kernels behind `Scope::for_each` and `Scope::for_each_mut`, written out like
// `#[offload_kernel]` expands them: the device kernel takes the parameters as one tuple, and the
// host has a stub of the same name that `kernel_of` refers to. The compiler instantiates them for
// each closure type the program launches.

// Handles of the kernels, for the host. The runtime's host code is also compiled for the device
// (where it never runs), and there the kernels are the device functions `kernel_of` doesn't take.
fn for_each_kernel<F: Fn(usize)>() -> Kernel<(F, usize)> {
    #[cfg(not(any(target_arch = "nvptx64", target_arch = "spirv")))]
    return kernel_of(for_each::<F>);
    #[cfg(any(target_arch = "nvptx64", target_arch = "spirv"))]
    unreachable!("kernels are launched from the host")
}

fn for_each_mut_kernel<T, F: Fn(usize, &mut T)>() -> Kernel<(F, *mut T, usize)> {
    #[cfg(not(any(target_arch = "nvptx64", target_arch = "spirv")))]
    return kernel_of(for_each_mut::<T, F>);
    #[cfg(any(target_arch = "nvptx64", target_arch = "spirv"))]
    unreachable!("kernels are launched from the host")
}

#[cfg(any(target_arch = "nvptx64", target_arch = "spirv"))]
fn global_id() -> usize {
    use core::gpu::{Dim::X, block_id, num_threads, thread_id};
    block_id(X) as usize * num_threads(X) as usize + thread_id(X) as usize
}

#[doc(hidden)]
#[cfg(any(target_arch = "nvptx64", target_arch = "spirv"))]
#[rustc_offload_kernel]
#[allow(improper_ctypes_definitions, improper_gpu_kernel_arg)]
pub unsafe extern "gpu-kernel" fn for_each<F: Fn(usize)>(offload_args: (F, usize)) {
    let (f, n) = offload_args;
    let i = global_id();
    if i < n {
        f(i);
    }
}

#[doc(hidden)]
#[cfg(not(any(target_arch = "nvptx64", target_arch = "spirv")))]
#[rustc_offload_kernel]
#[inline(never)]
pub fn for_each<F: Fn(usize)>(_: F, _: usize) {
    unimplemented!()
}

#[doc(hidden)]
#[cfg(any(target_arch = "nvptx64", target_arch = "spirv"))]
#[rustc_offload_kernel]
#[allow(improper_ctypes_definitions, improper_gpu_kernel_arg)]
pub unsafe extern "gpu-kernel" fn for_each_mut<T, F: Fn(usize, &mut T)>(
    offload_args: (F, *mut T, usize),
) {
    let (f, ptr, n) = offload_args;
    let i = global_id();
    if i < n {
        // SAFETY: `i` is in bounds, and no other work-item accesses element `i`.
        f(i, unsafe { &mut *ptr.add(i) });
    }
}

#[doc(hidden)]
#[cfg(not(any(target_arch = "nvptx64", target_arch = "spirv")))]
#[rustc_offload_kernel]
#[inline(never)]
pub fn for_each_mut<T, F: Fn(usize, &mut T)>(_: F, _: *mut T, _: usize) {
    unimplemented!()
}
