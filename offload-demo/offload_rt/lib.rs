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
#![feature(gpu_offload)]

use std::collections::HashMap;
use std::ffi::{CStr, c_void};
use std::future::{Future, IntoFuture};
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::ops::{Deref, DerefMut};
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
    pub const DEVICE_TYPE_HOST: u32 = 4;
    pub const ALLOC_TYPE_DEVICE: u32 = 1;
    pub const ALLOC_TYPE_MANAGED: u32 = 2;
    pub const SYMBOL_KIND_KERNEL: u32 = 0;

    #[link(name = "LLVMOffload")]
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
        let dev = &self.device.0;
        let k = dev.kernel(kernel.name())?;
        let size = range.launch_size()?;
        let mut params = MaybeUninit::<P>::uninit();
        args.write(self, params.as_mut_ptr())?;
        // The parameter tuple is the kernel's only argument (none if it is empty).
        let mut arg = params.as_mut_ptr().cast::<c_void>();
        let arg_size = size_of::<P>();
        let num_args = if arg_size == 0 { 0 } else { 1 };
        // SAFETY: liboffload copies the argument before returning.
        check(unsafe {
            ffi::olLaunchKernel(
                self.handle,
                dev.handle,
                k,
                &size,
                null(),
                num_args,
                &mut arg,
                &arg_size,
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
