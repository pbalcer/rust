#include "../SuppressLLVMWarnings.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/MemoryBufferRef.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/Regex.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/ValueMapper.h"

#include <optional>
#include <string>
#include <system_error>
#include <utility>

using namespace llvm;

// The device image is embedded as two exported symbols, which offload runtime
// libraries use to find the kernels:
//
//   extern const uint8_t  __rust_offload_image_data[];
//   extern const uint64_t __rust_offload_image_size;
//
// FIXME(offload): a table of images, so that one binary can carry images for
// several targets.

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

  // Embed the device image.
  Constant *Data = ConstantDataArray::getRaw(ImageBuf, ImageBuf.size(),
                                             Type::getInt8Ty(Ctx));
  // A runtime library linked into this module may already declare the symbols.
  auto Define = [&](StringRef Name, Constant *Init, Align A) {
    auto *GV = new GlobalVariable(M, Init->getType(), /*isConstant=*/true,
                                  GlobalValue::ExternalLinkage, Init, "");
    GV->setAlignment(A);
    if (GlobalValue *Old = M.getNamedValue(Name)) {
      Old->replaceAllUsesWith(GV);
      Old->eraseFromParent();
    }
    GV->setName(Name);
  };
  Define("__rust_offload_image_data", Data, Align(16));
  Define("__rust_offload_image_size", ConstantInt::get(I64, ImageBuf.size()),
         Align(8));

  return true;
}
