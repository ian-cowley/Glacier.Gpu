# Glacier.Gpu v2.0.0 Upgrade Plan

**Branch:** `feat/v2-major-upgrade` (off `main`, currently `v1.5.0`)  
**Target Framework:** `.NET 10+` (`net10.0`), `IsAotCompatible=true`, `EnableTrimAnalyzer=true`, `EnableAotAnalyzer=true`, `TreatWarningsAsErrors=true`  
**Downstream Wave 2 Consumers:** `Glacier.Tensor 2.0`, `Glacier.Vector 2.0`, `Glacier.Plot 2.0`

---

## 1. Phase 1 Repository Audit (`v1.5.0`)

### 1.1 Source Inventory & Gaps

| Area | Current State (`v1.5.0`) | Gap for `v2.0.0` |
| :--- | :--- | :--- |
| **`Common/GpuBuffer.cs`** | Supports `AllocateCuda`, `AllocateD3D12(ID3D12Device, ...)`, and `MetalComputeEngine.AllocateSharedBuffer<T>`. Lines `169–296` throw `NotSupportedException` on `CopyFromHost`, `CopyToHost`, and `CopyFromDevice` for AMD HIP, Vulkan, and D3D12. `AllocateD3D12` hardcodes `GpuDeviceType.DirectMlGeneric` and has no transfer queue binding. | Needs explicit backend discrimination (`GpuBackendKind`), full `CopyFromHost`/`CopyToHost`/`CopyFromDevice` + element-offset slice transfers across CUDA, HIP, Vulkan, D3D12, and Metal, plus `AllocateHip`, `AllocateVulkan`, `AllocateMetal`, `Allocate(IGpuEngine, ...)`, and `FromVulkanSlice`. |
| **`Common/IGpuEngine.cs` & Sync** | Each engine implements `Synchronize()`, while stream/context sync (`CuDriver.StreamSynchronize`, `HipDriver.DeviceSynchronize` vs broken Windows `hipCtxSynchronize` `801`, `VulkanContext.Synchronize`, `D3D12ComputeEngine.Synchronize`, `MetalComputeEngine.Synchronize`) is scattered across engine classes. | Needs a unified, AOT-safe `DeviceSync` helper covering engines, streams, contexts, multi-engine arrays, and `GpuBuffer<T>` wait barriers. |
| **`Drivers/` & `NativeDriverResolver.cs`** | `CuDriver`, `HipDriver`, `VulkanDriver`, `MetalDriver`, `DirectMlDriver` use `[LibraryImport]` or unmanaged function pointers. `NativeDriverResolver.cs` has `using System.Reflection;` for `Assembly` in `NativeLibrary.SetDllImportResolver`. | Remove `using System.Reflection;` from `NativeDriverResolver.cs`; ensure zero dynamic reflection anywhere in `src/` and enable `EnableTrimAnalyzer` + `EnableAotAnalyzer` in `Glacier.Gpu.csproj`. |
| **`Engines/AmdRdnaEngine.cs` & `Kernels/`** | Embedded `glacier_gpu_kernels.hsaco` is a 7-arch COv5 Clang Offload Bundle (`gfx1100`, `gfx1150`, `gfx1200`, `gfx1201`, `gfx90a`, `gfx942`, `gfx950`), loaded opaquely via `hipModuleLoadData`. No pure-C# bundle parser, COv5 vs COv6 validator, or single-target ELF extractor exists. | Add `HsacoBundle` (pure-C# `__CLANG_OFFLOAD_BUNDLE__` + AMDGPU ELF parser/extractor/COv5 validator), `AmdRdnaEngine.InspectEmbeddedHsaco()`, `LoadModuleForCurrentArch`, and COv5 `hiprtc` compilation helper (`TryCompileCov5WithHipRtc`). |
| **`Engines/D3D12ComputeEngine.cs`** | Has `UploadBuffer`, `DownloadBuffer`, and `AllocateDeviceBuffer`, but lacks device-to-device `CopyBuffer` and reusable transfer helper for standalone `GpuBuffer<T>.AllocateD3D12(ID3D12Device, ...)`. | Add `D3D12ComputeEngine.CopyBuffer` and an internal `ConditionalWeakTable<ID3D12Device, D3D12TransferContext>` so `GpuBuffer<T>` transfers work identically whether allocated from `D3D12ComputeEngine` or raw `ID3D12Device`. |
| **`Engines/VulkanContext.cs` & `VulkanEngine.cs`** | Has `VulkanDeviceBuffer` (`Upload`/`Download` via UMA or 32 MB staging), `VulkanMegaArena`, `VulkanCommandBatch`, and `VkResult -9` / zero-ICD guards on `IsSupported`/`EnumerateDevices`. Lacks GPU-to-GPU `CopyDeviceBuffer` (`vkCmdCopyBuffer`). | Add `VulkanContext.CopyDeviceBuffer` + `VulkanDeviceBuffer.CopyFrom(VulkanDeviceBuffer, ...)` and `GpuBuffer<T>` integration for both `VulkanDeviceBuffer` and `VulkanBufferSlice`. |
| **Wave 2 Zero-Copy / Staging Helpers** | `Glacier.Tensor` (`DeviceResidentTensor<T>`) and `Glacier.Vector` (`GpuVectorAccelerator`) manually wrap raw `CuDriver.MemHostAlloc` / `AllocateD3D12` and hit `NotSupportedException` on non-CUDA `GpuBuffer<T>.CopyFromHost`/`CopyToHost`. | Add `PinnedHostBuffer<T>`, `GpuMemoryCapabilities`, `GpuBufferPool<T>`, and offset-aware `GpuBuffer<T>` transfers so Wave 2 `Tensor`/`Vector` operate across all 5 backends with zero duplicated driver boilerplate. |
| **Build, CI & Packaging** | `Glacier.Gpu.csproj` is at `1.5.0`, sets `IsAotCompatible=true` (missing `EnableTrimAnalyzer` and `EnableAotAnalyzer`). `Directory.Packages.props` and `.github/workflows/publish-nuget.yml` target `net10.0` and filter `Hardware!=Gpu` on `ubuntu-latest`. | Bump `Glacier.Gpu.csproj` to `2.0.0`, add trim/AOT analyzers, keep `publish-nuget.yml` CI filter green, and ensure all tests guard cleanly against GPU-less VMs and `VkResult -9` / zero-ICD Vulkan loaders. |

---

## 2. Backward Compatibility & Native AOT Constraints

1. **100% v1.5.0 Public API Compatibility:**
   - All existing public types, constructors, properties, and methods on `CuDriver`, `HipDriver`, `VulkanDriver`, `MetalDriver`, `DirectMlDriver`, `NativeDriverResolver`, `NvidiaSassEngine`, `CudaGraphExecutor`, `AmdRdnaEngine`, `D3D12ComputeEngine`, `DirectMlEngine`, `DirectMlGraphDelegate`, `VulkanContext`, `VulkanEngine`, `VulkanDeviceBuffer`, `VulkanMegaArena`, `VulkanCommandBatch`, `MetalComputeEngine`, `HeterogeneousEngine`, `GpuEngineFactory`, `GpuBuffer<T>`, `UnifiedMemoryBlock<T>`, `GpuDeviceInfo`, `GpuDeviceType`, `PersistentRingBuffer`, `GpuWorkTask`, `TaskOpCode`, `KernelCompiler`, `KernelCache`, `KernelSources`, and `GlacierComputeBridge` remain source- and binary-compatible.
   - All new capabilities are strictly additive (`GpuBackendKind`, new `GpuBuffer<T>` factory/offset overloads, `DeviceSync`, `PinnedHostBuffer<T>`, `GpuMemoryCapabilities`, `GpuBufferPool<T>`, `HsacoBundle`).
2. **Native AOT & Zero Reflection:**
   - Enable `<IsAotCompatible>true</IsAotCompatible>`, `<EnableTrimAnalyzer>true</EnableTrimAnalyzer>`, and `<EnableAotAnalyzer>true</EnableAotAnalyzer>` in `src/Glacier.Gpu/Glacier.Gpu.csproj` with `<TreatWarningsAsErrors>true</TreatWarningsAsErrors>`.
   - Zero `System.Reflection` imports or dynamic reflection calls in `src/`. (`NativeDriverResolver.Resolve` uses the BCL-mandated `System.Reflection.Assembly` parameter type inline for `NativeLibrary.SetDllImportResolver`; `AmdRdnaEngine` reads embedded `.hsaco` streams via `typeof(AmdRdnaEngine).Assembly.GetManifestResourceStream`).
   - Verify with `dotnet publish -c Release -p:PublishAot=true` smoke check (`0` Glacier IL/trim/AOT warnings).
3. **Understated Naming & Honest Reporting:**
   - Avoid superlative labels anywhere in source, tests, docs, or commits.
   - Apple Metal (`MetalComputeEngine` / `GpuBuffer<T>.AllocateMetal`) remains strictly guarded behind `OperatingSystem.IsMacOS() || OperatingSystem.IsIOS()` and tested deterministically via `IMetalRuntime` mocks on Windows/Linux, clearly marked experimental until executed on Apple Silicon hardware.

---

## 3. Detailed `v2.0.0` Design

### 3.1 `GpuBackendKind` & Unified `GpuBuffer<T>`

#### Why `GpuBackendKind` is Required
On multi-GPU / multi-API hosts (e.g., Windows with RTX 4060 + Radeon 890M), `GpuDeviceType` alone is ambiguous:
- `GpuDeviceType.NvidiaDiscrete` could be backed by CUDA (`nvcuda.dll`), Vulkan (`vulkan-1.dll`), or D3D12 (`d3d12.dll`).
- `GpuDeviceType.AmdIntegratedApu` could be backed by AMD HIP (`amdhip64*.dll`), Vulkan (`vulkan-1.dll`), or D3D12 (`d3d12.dll`).
- `GpuBuffer<T>.AllocateD3D12(ID3D12Device, ...)` historically sets `GpuDeviceType.DirectMlGeneric`.

Adding `GpuBackendKind` disambiguates the transfer implementation while keeping `GpuDeviceType` backward-compatible:

```csharp
namespace Glacier.Gpu.Common;

public enum GpuBackendKind
{
    Unknown = 0,
    Cuda = 1,
    Hip = 2,
    Vulkan = 3,
    D3D12 = 4,
    Metal = 5,
    HostMapped = 6
}
```

#### `GpuBuffer<T>` Additions (preserving all existing constructors & methods)
- **Properties:**
  - `public GpuBackendKind BackendKind { get; }`
  - `public int DeviceOrdinal { get; }` (default `0`, tracks HIP/Vulkan/D3D12/Metal adapter index)
- **Allocation Factories:**
  - `AllocateCuda(int elementCount)` *(existing)*
  - `AllocateHip(int elementCount, int deviceOrdinal = 0)`
  - `AllocateHip(AmdRdnaEngine engine, int elementCount)`
  - `AllocateVulkan(VulkanContext context, int elementCount, uint usage = VulkanDriver.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)`
  - `AllocateVulkan(VulkanEngine engine, int elementCount, uint usage = VulkanDriver.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)`
  - `FromVulkanSlice(VulkanContext context, VulkanBufferSlice slice, int elementCount, GpuDeviceType deviceType = GpuDeviceType.VulkanGeneric)` *(non-owning view over a `VulkanMegaArena` 2 MiB slab slice; `Dispose()` detaches without freeing the parent slab)*
  - `AllocateD3D12(ID3D12Device device, int elementCount, ResourceFlags flags = ResourceFlags.None)` *(existing signature, now backed by `D3D12TransferContext` so `CopyFromHost`/`CopyToHost`/`CopyFromDevice` work out of the box)*
  - `AllocateD3D12(D3D12ComputeEngine engine, int elementCount, ResourceFlags flags = ResourceFlags.AllowUnorderedAccess)`
  - `AllocateMetal(MetalComputeEngine engine, int elementCount)`
  - `AllocateMetal(MetalComputeEngine engine, ReadOnlySpan<T> initialData)`
  - `Allocate(IGpuEngine engine, int elementCount)` & `Allocate(IGpuEngine engine, ReadOnlySpan<T> initialData)` *(polymorphic factory dispatching to CUDA / HIP / Vulkan / D3D12 / Metal; for `HeterogeneousEngine`, allocates on its primary CUDA engine or exposes explicit `engine.Nvidia` / `engine.Amd`)*
- **Unified Transfers (full-buffer + element-offset slices):**
  - `CopyFromHost(ReadOnlySpan<T> hostSpan, IntPtr stream = default)` *(existing)*
  - `CopyFromHost(ReadOnlySpan<T> hostSpan, int dstElementOffset, IntPtr stream = default)`
  - `CopyToHost(Span<T> hostSpan, IntPtr stream = default)` *(existing)*
  - `CopyToHost(Span<T> hostSpan, int srcElementOffset, IntPtr stream = default)`
  - `CopyFromDevice(GpuBuffer<T> source, IntPtr stream = default)` *(existing)*
  - `CopyFromDevice(GpuBuffer<T> source, int srcElementOffset, int dstElementOffset, int elementCount, IntPtr stream = default)`

#### Backend Transfer Implementation Matrix

| `BackendKind` | `CopyFromHost` | `CopyToHost` | `CopyFromDevice` | Disposal |
| :--- | :--- | :--- | :--- | :--- |
| **`Cuda`** | `CuDriver.MemcpyHtoD` / `MemcpyHtoDAsync` | `CuDriver.MemcpyDtoH` / `MemcpyDtoHAsync` | `CuDriver.MemcpyDtoD` / `MemcpyDtoDAsync` | `CuDriver.MemFree` |
| **`Hip`** | `HipDriver.MemcpyHtoD` / `MemcpyHtoDAsync` + `DeviceSynchronize` (when `stream == 0`) | `HipDriver.MemcpyDtoH` / `MemcpyDtoHAsync` + `DeviceSynchronize` (when `stream == 0`) | `HipDriver.MemcpyDtoD` / `MemcpyDtoDAsync` + `DeviceSynchronize` (when `stream == 0`) | `HipDriver.Free` |
| **`Vulkan`** | `VulkanContext.UploadDeviceBuffer` (direct `vkMapMemory` on UMA, or 32 MB `HOST_CACHED` staging + `vkCmdCopyBuffer` on discrete) | `VulkanContext.DownloadDeviceBuffer` (direct `vkMapMemory` or staging + `vkCmdCopyBuffer`) | `VulkanContext.CopyDeviceBuffer` (`vkCmdCopyBuffer` with offset & transfer barrier; verifies matching `VulkanContext`) | `VulkanDeviceBuffer.Dispose()` (or no-op for non-owning `FromVulkanSlice`) |
| **`D3D12`** | `D3D12TransferContext.Upload` (`HeapType.Upload` + `CopyBufferRegion` + fence wait) | `D3D12TransferContext.Download` (`Common -> CopySource` barrier + `CopyBufferRegion` to `HeapType.Readback` + `CopySource -> Common` + fence wait) | `D3D12TransferContext.CopyBuffer` (`CopyBufferRegion` between same-device resources + fence wait) | `ID3D12Resource.Dispose()` |
| **`Metal`** | `Buffer.MemoryCopy` into `MTLStorageModeShared` contents pointer (+ optional `MetalComputeEngine.Synchronize()`) | `MetalComputeEngine.Synchronize()` + `Buffer.MemoryCopy` from `MTLStorageModeShared` contents | `Buffer.MemoryCopy` between shared Metal buffers | `MetalNativeHandleLease.Dispose()` (`release`) |
| **`HostMapped`** | `Buffer.MemoryCopy` (when `DevicePointer != IntPtr.Zero`) | `Buffer.MemoryCopy` | `Buffer.MemoryCopy` | Invokes `_freeAction` / `_underlyingResource.Dispose()` |

- **Note on `AmdRdnaEngine` HIP Context/Device Currency:** Windows `amdhip64*.dll` returns `hipErrorNotSupported (801)` on `hipCtxSynchronize`. All synchronous HIP buffer transfers in `GpuBuffer<T>` and `DeviceSync.SynchronizeHip` use `HipDriver.SetDevice(deviceOrdinal)` / `CtxSetCurrent` (when context exists) and `HipDriver.DeviceSynchronize()` (or `HipDriver.StreamSynchronize(stream)` for non-zero streams).
- **Note on `GpuBuffer<T>` Cross-Backend `CopyFromDevice`:** Calling `CopyFromDevice` between incompatible `BackendKind`s (or different Vulkan/D3D12 device instances) throws `NotSupportedException` without hidden PCIe round-trips. Callers needing explicit cross-adapter transfer can use `CopyToHost` -> `CopyFromHost` or a `PinnedHostBuffer<T>`.

---

### 3.2 Unified `DeviceSync` (`src/Glacier.Gpu/Common/DeviceSync.cs`)

```csharp
namespace Glacier.Gpu.Common;

public static class DeviceSync
{
    public static void Synchronize(IGpuEngine engine);
    public static void SynchronizeAll(params ReadOnlySpan<IGpuEngine?> engines);
    public static bool TrySynchronize(IGpuEngine? engine, out Exception? error);

    public static void SynchronizeCuda(IntPtr stream = default);
    public static void SynchronizeHip(IntPtr stream = default, int deviceOrdinal = 0);
    public static void SynchronizeVulkan(VulkanContext context);
    public static void SynchronizeVulkan(VulkanEngine engine);
    public static void SynchronizeD3D12(D3D12ComputeEngine engine);
    public static void SynchronizeMetal(MetalComputeEngine engine);

    public static void WaitForBuffer<T>(GpuBuffer<T> buffer, IntPtr stream = default) where T : unmanaged;
}
```

- `WaitForBuffer<T>` synchronizes the specific backend and optional stream owning the `GpuBuffer<T>` (`Cuda` -> `StreamSynchronize`/`CtxSynchronize`, `Hip` -> `StreamSynchronize`/`DeviceSynchronize`, `Vulkan` -> `VulkanContext.Synchronize`, `D3D12` -> `D3D12TransferContext.Synchronize`, `Metal` -> `MetalComputeEngine.Synchronize`).

---

### 3.3 Multi-Arch COv5 `.hsaco` Utilities (`src/Glacier.Gpu/Compilation/HsacoBundle.cs`)

A zero-dependency, Native-AOT-safe parser and builder/validator for AMD Clang Offload Bundles (`__CLANG_OFFLOAD_BUNDLE__`) and AMDGPU ELF Code Objects:

```csharp
namespace Glacier.Gpu.Compilation;

public enum HsacoCodeObjectVersion
{
    Unknown = 0,
    CodeObjectV4 = 4, // EI_ABIVERSION == 2 (HIP 5.x compatibility)
    CodeObjectV5 = 5, // EI_ABIVERSION == 3 (ROCm 6.x / 7.x + Windows amdhip64_6/7)
    CodeObjectV6 = 6  // EI_ABIVERSION >= 4 (ROCm 7.2 default; fails on Windows with error 303)
}

public sealed record HsacoCodeObjectEntry(
    string Triple,
    string TargetArch,
    ulong Offset,
    ulong Size,
    int WarpSize,
    HsacoCodeObjectVersion CodeObjectVersion,
    bool IsValidElf);

public sealed record HsacoBundleInfo(
    bool IsBundled,
    IReadOnlyList<HsacoCodeObjectEntry> Entries,
    bool HasCodeObjectV5,
    bool ContainsCodeObjectV6);

public sealed record HsacoValidationResult(
    bool IsValid,
    bool IsWindowsCompatible,
    bool SupportsTargetArch,
    string? MatchedTriple,
    HsacoCodeObjectVersion CodeObjectVersion,
    string DiagnosticMessage);
```

Capabilities:
1. **`HsacoBundle.Inspect(ReadOnlySpan<byte> image)` / `TryInspect(...)`:** Parses both multi-arch `__CLANG_OFFLOAD_BUNDLE__` blobs (reading `uint64_t` entry count, offsets, sizes, and triple strings) and single-target AMDGPU ELF (`0x7F 'E' 'L' 'F'`, `e_machine == 0xE0` `EM_AMDGPU`, `e_ident[8]` `EI_ABIVERSION` mapped to `CodeObjectV4`/`V5`/`V6`, `e_flags & 0xFF` `EF_AMDGPU_MACH` fallback).
2. **`HsacoBundle.ExtractTargetElf(ReadOnlySpan<byte> image, string targetArch, out byte[] elfBytes)` / `TryGetTargetSlice(...)`:** Extracts the exact single-architecture ELF `.hsaco` slice from a multi-arch bundle.
3. **`HsacoBundle.ValidateCov5(ReadOnlySpan<byte> image, string? targetArch = null)`:** Detects missing target architectures and warns/fails early if any embedded code object is `CodeObjectV6` (preventing cryptic `hipErrorSharedObjectInitFailed (303)` on Windows `amdhip64*.dll`).
4. **`AmdRdnaEngine` & `HipDriver` Integration:**
   - `AmdRdnaEngine.InspectEmbeddedHsaco()` returns `HsacoBundleInfo` for `glacier_gpu_kernels.hsaco`.
   - `AmdRdnaEngine.LoadModuleForCurrentArch(ReadOnlySpan<byte> hsacoOrBundle)` inspects the bundle, verifies `GcnArchName` compatibility (extracting the matching target ELF when bundled or passing directly), and calls `LoadModule`.
   - `HipDriver.TryCompileCov5WithHipRtc(string hipSource, string targetArch, out byte[] hsacoBytes, out string? compilerLog)` invokes `hiprtc` with `--offload-arch=<arch>` and `-mcode-object-version=5` (with clean fallback if `hiprtc` is absent or an older `hiprtc` rejects `-mcode-object-version=5`).

---

### 3.4 Zero-Copy & Staging Helpers for Wave 2 (`Glacier.Tensor 2.0` & `Glacier.Vector 2.0`)

1. **`PinnedHostBuffer<T>` (`src/Glacier.Gpu/Common/PinnedHostBuffer.cs`):**
   - Allocates page-locked / host-mapped memory backed by:
     - `CuDriver.MemHostAlloc` (`PORTABLE | DEVICEMAP`) for `GpuBackendKind.Cuda`
     - `HipDriver.HostMalloc` (`HIP_HOST_MALLOC_MAPPED | HIP_HOST_MALLOC_PORTABLE`) for `GpuBackendKind.Hip`
     - `NativeMemory.AlignedAlloc(..., 64)` for `Vulkan`, `D3D12`, `Metal`, or CPU fallback
   - Exposes `Span<T>`, `ReadOnlySpan<T>`, `HostPointer`, `DevicePointer`, `IsDeviceMapped`, `IsDriverPinned`, `BackendKind`.
   - Directly replaces manual `CuDriver.MemHostAlloc` staging arrays in `Glacier.Vector` (`GpuVectorAccelerator`) and `Glacier.Tensor`.
2. **`GpuMemoryCapabilities` (`src/Glacier.Gpu/Common/GpuMemoryCapabilities.cs`):**
   - `public static GpuMemoryCapabilities FromEngine(IGpuEngine engine)` returning:
     - `BackendKind`, `DeviceType`, `IsUnifiedMemory`, `PreferDeviceLocalStaging`, `SupportsBufferDeviceAddress`, `SupportsAsyncCopy`, `SupportsPersistentRingBuffer`, `SupportsIntegerDotProduct`, `WarpSize`, `MaxStorageBufferRange`, `RecommendedStagingChunkBytes`.
3. **`GpuBufferPool<T>` (`src/Glacier.Gpu/Common/GpuBufferPool.cs`):**
   - Thread-safe per-backend power-of-two bucket pool (`Rent(int minElements)`, `Return(GpuBuffer<T>)`, `Trim()`, `Dispose()`) backed by `IGpuEngine` so `Glacier.Tensor` autograd scratch workspaces and `Glacier.Vector` query buffers avoid repeated `cuMemAlloc` / `hipMalloc` / `vkCreateBuffer` / `CreateCommittedResource` overhead.

---

## 4. CI Safety & Hardware Testing Matrix

### 4.1 Hardware Tests vs GPU-less CI Safety
- **Local Multi-GPU Workstation:**
  - NVIDIA RTX 4060 Laptop (`sm_89`): CUDA `GpuBuffer<T>` (`AllocateCuda`, HtoD/DtoH/DtoD, offset slices, `PinnedHostBuffer<T>`, `DeviceSync`, `GpuBufferPool<T>`).
  - AMD Radeon 890M (`gfx1150`, Wave32): HIP `GpuBuffer<T>` (`AllocateHip`, HtoD/DtoH/DtoD, `DeviceSync.SynchronizeHip`, `HsacoBundle.Inspect`, `LoadModuleForCurrentArch`), D3D12 `GpuBuffer<T>` (`AllocateD3D12` both overloads + `CopyFromHost`/`CopyToHost`/`CopyFromDevice`), Vulkan `GpuBuffer<T>` (`AllocateVulkan` + `FromVulkanSlice` + `CopyDeviceBuffer` on both RTX 4060 and Radeon 890M!).
  - Apple Metal: `MetalComputeEngine` + `GpuBuffer<T>.AllocateMetal` + `DeviceSync.SynchronizeMetal` tested via `MockMetalRuntime` on Windows/Linux, and guarded on real `osx-arm64` hardware.
- **GPU-less GitHub Actions VMs (`ubuntu-latest` / `windows-latest`):**
  - Every physical hardware test carries `[Trait("Hardware", "Gpu")]` AND checks driver/adapter availability safely at the start of the test (never failing on `VkResult -9` `VK_ERROR_INCOMPATIBLE_DRIVER`, zero-ICD Vulkan loaders, missing `nvcuda.dll`/`amdhip64*.dll`, or missing D3D12 hardware adapters).
  - Non-GPU unit tests (`V2UpgradeTests.cs` CPU-safe suite) validate `GpuBuffer<T>` contracts, `HsacoBundle` COv4/COv5/COv6 binary parsing & extraction, `DeviceSync` null/disposed guards, `PinnedHostBuffer<T>` CPU fallback, `GpuMemoryCapabilities`, `GpuBufferPool<T>`, and `MetalComputeEngine` mock `GpuBuffer<T>` round-trips.

---

## 5. Verification & Status (`v2.0.0` Implemented)

1. **Implementation & Version Bump:**
   - Bumped `src/Glacier.Gpu/Glacier.Gpu.csproj` to `<Version>2.0.0</Version>`, added `<EnableTrimAnalyzer>true</EnableTrimAnalyzer>` and `<EnableAotAnalyzer>true</EnableAotAnalyzer>`, and removed `using System.Reflection;` from `NativeDriverResolver.cs`.
   - Implemented `GpuBackendKind`, unified `GpuBuffer<T>` (`AllocateCuda`, `AllocateHip`, `AllocateVulkan`, `FromVulkanSlice`, `AllocateD3D12`, `AllocateMetal`, polymorphic `Allocate`, offset-aware `CopyFromHost`/`CopyToHost`/`CopyFromDevice`), `D3D12TransferContext`, `VulkanDeviceBuffer.IsHostCached` (`HOST_CACHED` bulk download routing for `105x–668x` speedup on `16 MB` `DtoH`), `DeviceSync`, `HsacoBundle`, `HipDriver.TryCompileCov5WithHipRtc`, `PinnedHostBuffer<T>`, `GpuMemoryCapabilities`, and `GpuBufferPool<T>`.
2. **Testing & Benchmarks:**
   - Added `tests/Glacier.Gpu.Tests/V2UpgradeTests.cs` (`13` new test methods covering CPU-safe/CI contracts, `HsacoBundle`, `MockMetalRuntime`, and physical RTX 4060 CUDA + Radeon 890M HIP + multi-adapter Vulkan + D3D12 + `HeterogeneousEngine`).
   - Added `Benchmark8_UnifiedGpuBufferTransfersAndPooling` in `benchmarks/Glacier.Gpu.Benchmarks/RealWorldBenchmarks.cs` and verified on local RTX 4060 + Radeon 890M (`-c Release -p:NuGetAudit=false`).
3. **Documentation Updates:**
   - Updated `README.md`, `CHANGELOG.md`, `docs/benchmarks.md`, `docs/architecture.md`, `docs/manual.md`, `docs/tutorials/01_getting_started.md`, and `docs/V2_UPGRADE_PLAN.md`.
4. **Gates:**
   - `dotnet build Glacier.Gpu.slnx -c Release --no-incremental -p:NuGetAudit=false` (`0` warnings, `0` errors)
   - `dotnet test Glacier.Gpu.slnx -c Release --no-build -p:NuGetAudit=false`: `107` passed, `0` failed, `0` skipped
   - `dotnet test tests/Glacier.Gpu.Tests/Glacier.Gpu.Tests.csproj -c Release --no-build -p:NuGetAudit=false --filter "Hardware!=Gpu"`: `65` passed, `0` failed, `0` skipped
   - Native AOT smoke check (`PublishAot=true` on `Glacier.Gpu.Demo`): `0` IL/trim/AOT warnings, native binary executed cleanly on RTX 4060 + Radeon 890M
   - `python ..\scripts\security_check.py .`: exit `0`
