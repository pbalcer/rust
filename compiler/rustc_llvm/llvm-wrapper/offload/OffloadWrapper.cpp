#include "../SuppressLLVMWarnings.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/Linker/Linker.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/MemoryBufferRef.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/Regex.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/ValueMapper.h"

#include <optional>
#include <string>
#include <system_error>
#include <utility>

using namespace llvm;

// Clone OldFn into NewFn, remapping its arguments to RebuiltArgs.
// Each arg of OldFn is replaced with the corresponding value in RebuiltArgs.
// For scalars, RebuiltArgs contains the value cast and/or truncated to the
// original type.
extern "C" void LLVMRustOffloadMapper(LLVMValueRef OldFn, LLVMValueRef NewFn,
                                      const LLVMValueRef *RebuiltArgs) {
  llvm::Function *oldFn = llvm::unwrap<llvm::Function>(OldFn);
  llvm::Function *newFn = llvm::unwrap<llvm::Function>(NewFn);

  // Map old arguments to the values rebuilt from the new arguments.
  llvm::ValueToValueMapTy vmap;
  unsigned i = 0;
  for (auto &oldArg : oldFn->args()) {
    vmap[&oldArg] = unwrap<Value>(RebuiltArgs[i++]);
  }

  llvm::SmallVector<llvm::ReturnInst *, 8> returns;
  llvm::CloneFunctionInto(newFn, oldFn, vmap,
                          llvm::CloneFunctionChangeType::LocalChangesOnly,
                          returns);

  BasicBlock &entry = newFn->getEntryBlock();
  BasicBlock &clonedEntry = *std::next(newFn->begin());

  if (entry.getTerminator())
    entry.getTerminator()->eraseFromParent();

  IRBuilder<> B(&entry);
  B.CreateBr(&clonedEntry);
}

// Host-side runtime glue on top of liboffload. rustc's codegen emits direct
// liboffload calls for memory transfers and kernel launches, and calls these
// helpers to find (and lazily set up) the device, context, program, queue and
// kernel handles. They are linked into the host module in the final stage,
// next to the embedded device image.
//
// Per-device state (`%rust_offload.state`) is {device, context, program,
// queue}. Every kernel has its own `[64 x ptr]` cache of symbol handles,
// indexed by the device index. Only devices that can load the embedded image
// are counted.
//
// FIXME(offload): none of this is thread safe, and nothing is torn down.
static const char RuntimeIR[] = R"IR(
%rust_offload.state = type { ptr, ptr, ptr, ptr }

@__rust_offload_image_data = external constant i8
@__rust_offload_image_size = external constant i64
@stderr = external global ptr

@rust_offload.inited = internal global i1 false
@rust_offload.ndev = internal global i32 0
@rust_offload.devs = internal global [64 x ptr] zeroinitializer
@rust_offload.states = internal global [64 x %rust_offload.state] zeroinitializer
@rust_offload.err_fmt = private unnamed_addr constant [24 x i8] c"rust offload error: %s\0A\00"
@rust_offload.bad_dev = private unnamed_addr constant [26 x i8] c"invalid offload device id\00"

declare i32 @fprintf(ptr, ptr, ...)
declare void @abort() noreturn nounwind

declare ptr @olInit(ptr)
declare ptr @olIterateDevices(ptr, ptr)
declare ptr @olGetDeviceInfo(ptr, i32, i64, ptr)
declare ptr @olIsValidBinary(ptr, ptr, i64, ptr)
declare ptr @olCreateContext(i64, ptr, ptr)
declare ptr @olCreateProgram(ptr, ptr, ptr, i64, ptr)
declare ptr @olCreateQueue(ptr, ptr, ptr)
declare ptr @olGetSymbol(ptr, ptr, i32, ptr)

define void @__rust_offload_fail(ptr %msg) cold noreturn {
entry:
  %e = load ptr, ptr @stderr
  %0 = call i32 (ptr, ptr, ...) @fprintf(ptr %e, ptr @rust_offload.err_fmt, ptr %msg)
  call void @abort()
  unreachable
}

; `%r` is an `ol_result_t`: NULL on success, else `ol_error_struct_t *`
; (`{ ol_errc_t Code; const char *Details; }`).
define void @__rust_offload_check(ptr %r) {
entry:
  %ok = icmp eq ptr %r, null
  br i1 %ok, label %done, label %fail
fail:
  %dp = getelementptr inbounds i8, ptr %r, i64 8
  %d = load ptr, ptr %dp
  call void @__rust_offload_fail(ptr %d)
  unreachable
done:
  ret void
}

define internal zeroext i1 @rust_offload.device_cb(ptr %dev, ptr %user) {
entry:
  %ty = alloca i32, align 4
  %valid = alloca i8, align 1
  store i32 0, ptr %ty
  store i8 0, ptr %valid
  ; OL_DEVICE_INFO_TYPE
  %r = call ptr @olGetDeviceInfo(ptr %dev, i32 0, i64 4, ptr %ty)
  %t = load i32, ptr %ty
  ; OL_DEVICE_TYPE_HOST: host memory is passed as NULL to olMemcpy instead.
  %ishost = icmp eq i32 %t, 4
  br i1 %ishost, label %skip, label %check
check:
  %sz = load i64, ptr @__rust_offload_image_size
  %r2 = call ptr @olIsValidBinary(ptr %dev, ptr @__rust_offload_image_data, i64 %sz, ptr %valid)
  %r2ok = icmp eq ptr %r2, null
  %v = load i8, ptr %valid
  %vok = icmp ne i8 %v, 0
  %use = and i1 %r2ok, %vok
  br i1 %use, label %add, label %skip
add:
  %n = load i32, ptr @rust_offload.ndev
  %full = icmp uge i32 %n, 64
  br i1 %full, label %skip, label %store
store:
  %n64 = zext i32 %n to i64
  %slot = getelementptr inbounds [64 x ptr], ptr @rust_offload.devs, i64 0, i64 %n64
  store ptr %dev, ptr %slot
  %n1 = add i32 %n, 1
  store i32 %n1, ptr @rust_offload.ndev
  br label %skip
skip:
  ret i1 true
}

define void @__rust_offload_init() {
entry:
  %i = load i1, ptr @rust_offload.inited
  br i1 %i, label %done, label %init
init:
  %r = call ptr @olInit(ptr null)
  call void @__rust_offload_check(ptr %r)
  %r2 = call ptr @olIterateDevices(ptr @rust_offload.device_cb, ptr null)
  call void @__rust_offload_check(ptr %r2)
  store i1 true, ptr @rust_offload.inited
  br label %done
done:
  ret void
}

define i32 @__rust_offload_num_devices() {
entry:
  call void @__rust_offload_init()
  %n = load i32, ptr @rust_offload.ndev
  ret i32 %n
}

; Returns the state of device `%id` (a negative id selects device 0), creating
; its context, program and queue on first use.
define ptr @__rust_offload_device(i32 %id) {
entry:
  call void @__rust_offload_init()
  %neg = icmp slt i32 %id, 0
  %idx = select i1 %neg, i32 0, i32 %id
  %n = load i32, ptr @rust_offload.ndev
  %bad = icmp uge i32 %idx, %n
  br i1 %bad, label %fail, label %ok
fail:
  call void @__rust_offload_fail(ptr @rust_offload.bad_dev)
  unreachable
ok:
  %idx64 = zext i32 %idx to i64
  %st = getelementptr inbounds [64 x %rust_offload.state], ptr @rust_offload.states, i64 0, i64 %idx64
  %ctxp = getelementptr inbounds %rust_offload.state, ptr %st, i32 0, i32 1
  %ctx0 = load ptr, ptr %ctxp
  %have = icmp ne ptr %ctx0, null
  br i1 %have, label %done, label %setup
setup:
  %devslot = getelementptr inbounds [64 x ptr], ptr @rust_offload.devs, i64 0, i64 %idx64
  %dev = load ptr, ptr %devslot
  store ptr %dev, ptr %st
  %r1 = call ptr @olCreateContext(i64 1, ptr %st, ptr %ctxp)
  call void @__rust_offload_check(ptr %r1)
  %ctx = load ptr, ptr %ctxp
  %progp = getelementptr inbounds %rust_offload.state, ptr %st, i32 0, i32 2
  %sz = load i64, ptr @__rust_offload_image_size
  %r2 = call ptr @olCreateProgram(ptr %ctx, ptr %dev, ptr @__rust_offload_image_data, i64 %sz, ptr %progp)
  call void @__rust_offload_check(ptr %r2)
  %qp = getelementptr inbounds %rust_offload.state, ptr %st, i32 0, i32 3
  %r3 = call ptr @olCreateQueue(ptr %ctx, ptr %dev, ptr %qp)
  call void @__rust_offload_check(ptr %r3)
  br label %done
done:
  ret ptr %st
}

; Returns the handle of kernel `%name` on the device of `%st`, caching it in
; the kernel's `[64 x ptr]` cache.
define ptr @__rust_offload_kernel(ptr %st, ptr %cache, ptr %name) {
entry:
  %stv = ptrtoint ptr %st to i64
  %base = ptrtoint ptr @rust_offload.states to i64
  %off = sub i64 %stv, %base
  %idx = udiv i64 %off, 32
  %slot = getelementptr inbounds [64 x ptr], ptr %cache, i64 0, i64 %idx
  %k0 = load ptr, ptr %slot
  %have = icmp ne ptr %k0, null
  br i1 %have, label %done, label %lookup
lookup:
  %progp = getelementptr inbounds %rust_offload.state, ptr %st, i32 0, i32 2
  %prog = load ptr, ptr %progp
  ; OL_SYMBOL_KIND_KERNEL
  %r = call ptr @olGetSymbol(ptr %prog, ptr %name, i32 0, ptr %slot)
  call void @__rust_offload_check(ptr %r)
  br label %done
done:
  %k = load ptr, ptr %slot
  ret ptr %k
}
)IR";

static const char *const RuntimeSymbols[] = {
    "__rust_offload_image_data", "__rust_offload_image_size",
    "__rust_offload_fail",       "__rust_offload_check",
    "__rust_offload_init",       "__rust_offload_num_devices",
    "__rust_offload_device",     "__rust_offload_kernel",
};

static bool usesOffloadRuntime(Module &M) {
  return M.getFunction("__rust_offload_device") ||
         M.getFunction("__rust_offload_num_devices");
}

static bool reportAndFailWrappingImages(Error E, const char *What) {
  handleAllErrors(std::move(E), [&](const ErrorInfoBase &EI) {
    errs() << "LLVMRustOffloadWrapImages: " << What << ": " << EI.message()
           << "\n";
  });
  return false;
}

/// Returns the target architecture (e.g. "sm_86") named by the `.target`
/// directive of the given PTX text. The result points into `PtxBuf`.
static Expected<StringRef> getPtxArch(MemoryBufferRef PtxBuf) {
  const Regex TargetRe("^\\.target[[:space:]]+([^,[:space:]]+)",
                       Regex::Newline);

  SmallVector<StringRef, 2> M;
  if (!TargetRe.match(PtxBuf.getBuffer(), &M))
    return createStringError("no .target directive in %s",
                             PtxBuf.getBufferIdentifier().str().c_str());

  return M[1];
}

static Expected<std::unique_ptr<MemoryBuffer>>
assembleWithPtxas(MemoryBufferRef PtxBuf) {
  Expected<StringRef> ArchOrErr = getPtxArch(PtxBuf);
  if (!ArchOrErr)
    return ArchOrErr.takeError();

  const ErrorOr<std::string> Ptxas = sys::findProgramByName("ptxas");
  if (!Ptxas)
    return createStringError(Ptxas.getError(), "ptxas not found in PATH");

  SmallString<128> CubinFilePath;
  if (std::error_code E =
          sys::fs::createTemporaryFile("rust-offload", "cubin", CubinFilePath))
    return errorCodeToError(E);

  auto Cleanup = scope_exit([&] {
    if (std::error_code E = sys::fs::remove(CubinFilePath))
      (void)reportAndFailWrappingImages(
          errorCodeToError(E), "assembleWithPtxas: CubinFilePath cleanup");
  });

  const StringRef Args[] = {
      *Ptxas,     "-m64",          "-O3",         "--gpu-name",
      *ArchOrErr, "--output-file", CubinFilePath, PtxBuf.getBufferIdentifier(),
  };

  std::string ErrorMsg;
  const int Status =
      sys::ExecuteAndWait(*Ptxas, Args, std::nullopt, {}, 0, 0, &ErrorMsg);

  if (Status != 0)
    return createStringError("assembleWithPtxas: status %d: %s", Status,
                             ErrorMsg.c_str());

  ErrorOr<std::unique_ptr<MemoryBuffer>> CubinOrError =
      MemoryBuffer::getFileAsStream(CubinFilePath);
  if (!CubinOrError)
    return errorCodeToError(CubinOrError.getError());

  return std::move(*CubinOrError);
}

extern "C" bool LLVMRustOffloadWrapImages(LLVMModuleRef HostMRef,
                                          const char *DeviceImagePath) {
  Module &M = *unwrap(HostMRef);
  if (!usesOffloadRuntime(M))
    return true;

  ErrorOr<std::unique_ptr<MemoryBuffer>> BufOrErr =
      MemoryBuffer::getFile(DeviceImagePath);
  if (std::error_code EC = BufOrErr.getError())
    return reportAndFailWrappingImages(createFileError(DeviceImagePath, EC),
                                       "device image");
  std::unique_ptr<MemoryBuffer> Buf = std::move(*BufOrErr);

  std::unique_ptr<MemoryBuffer> DeviceImage;
  StringRef Ext = sys::path::extension(DeviceImagePath);
  if (Ext == ".ptx") {
    Expected<std::unique_ptr<MemoryBuffer>> CubinOrErr =
        assembleWithPtxas(Buf->getMemBufferRef());
    if (!CubinOrErr)
      return reportAndFailWrappingImages(CubinOrErr.takeError(), "ptxas");
    DeviceImage = std::move(*CubinOrErr);
  } else if (Ext == ".elf" || Ext == ".spv") {
    DeviceImage = std::move(Buf);
  } else {
    return reportAndFailWrappingImages(
        createStringError("unsupported device image %s: expected .ptx, .elf or .spv",
                          DeviceImagePath),
        "device image path");
  }

  StringRef ImageBuf = DeviceImage->getBuffer();
  LLVMContext &Ctx = M.getContext();
  Type *I64 = Type::getInt64Ty(Ctx);

  // Embed the device image. liboffload copies it when creating a program.
  Constant *Data = ConstantDataArray::getRaw(ImageBuf, ImageBuf.size(),
                                             Type::getInt8Ty(Ctx));
  auto *ImageGV =
      new GlobalVariable(M, Data->getType(), /*isConstant=*/true,
                         GlobalValue::ExternalLinkage, Data,
                         "__rust_offload_image_data");
  ImageGV->setAlignment(Align(16));
  new GlobalVariable(M, I64, /*isConstant=*/true, GlobalValue::ExternalLinkage,
                     ConstantInt::get(I64, ImageBuf.size()),
                     "__rust_offload_image_size");

  // rustc's context discards value names, which the IR parser can't handle.
  const bool DiscardNames = Ctx.shouldDiscardValueNames();
  Ctx.setDiscardValueNames(false);
  SMDiagnostic Diag;
  std::unique_ptr<Module> Runtime = parseAssemblyString(RuntimeIR, Diag, Ctx);
  Ctx.setDiscardValueNames(DiscardNames);
  if (!Runtime) {
    Diag.print("rust-offload-runtime", errs());
    return false;
  }
  Runtime->setDataLayout(M.getDataLayout());
  Runtime->setTargetTriple(M.getTargetTriple());
  if (Linker::linkModules(M, std::move(Runtime)))
    return reportAndFailWrappingImages(
        createStringError("failed to link the offload runtime glue"), "link");

  for (const char *Name : RuntimeSymbols)
    if (GlobalValue *GV = M.getNamedValue(Name))
      if (!GV->isDeclaration())
        GV->setLinkage(GlobalValue::InternalLinkage);
  return true;
}
