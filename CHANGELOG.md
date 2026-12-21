# Changelog

All notable changes to `Glacier.Gpu` are documented here.

## v2.1.0 (2026-12-21)

- **Apple Silicon M6 Metal 4 Verification & AAPCS64 ABI Fixes:** Changed `objc_msgSend` `NSError**` helpers in `MetalDriver.cs` from `out IntPtr` to `ref IntPtr` (`MsgSend_IntPtr_IntPtr_RefIntPtr`, `MsgSend_IntPtr_IntPtr_IntPtr_RefIntPtr`) for AAPCS64 compliance, added `MTLGPUFamily.Apple11` detection (`12` GPU cores for base Apple M6), updated `IMetalRuntime.cs` and `MetalComputeEngine.cs`, and expanded `MetalBackendTests.cs`.
- **Naming Alignment:** Updated `Glacier.Strix` comments/references in `VulkanCommandBatch.cs` and `VulkanMegaArena.cs` to `Glacier.Engine`.
- **Verified Apple M6 Benchmarks** (`MTLGPUFamilyApple11`, `macOS 27.3.0`, `.NET 10.0.16`, Release, `DOTNET_GCHeapHardLimit=0x200000000`):
  - `dispatch_latency_vector_add` (`N=4096`, 500 back-to-back commit+wait dispatches): `90.62 us/dispatch` (median `45.3095 ms`).
  - `vector_add_fp32_uma` (`64 MiB/vec`, `192 MiB` total, zero-copy `MTLStorageModeShared`): `127.85 GB/s` (median `1.5747 ms`).

## v2.0.0

- **Unified `GpuBuffer<T>` Across All Backends:** Added `GpuBackendKind` (`Cuda`, `Hip`, `Vulkan`, `D3D12`, `Metal`, `HostMapped`) and `DeviceOrdinal` to `GpuBuffer<T>`, eliminating `NotSupportedException` for AMD HIP, Vulkan, and Direct3D 12 `CopyFromHost`, `CopyToHost`, and `CopyFromDevice` transfers while maintaining 100% `v1.5.0` API compatibility (`AllocateD3D12(ID3D12Device, ...)` retains `GpuDeviceType.DirectMlGeneric` with `BackendKind == GpuBackendKind.D3D12`).
- **New `GpuBuffer<T>` Allocation Factories & Sliced Transfers:** Added `AllocateHip`, `AllocateVulkan`, `FromVulkanSlice` (offset-aware non-owning view over `VulkanMegaArena` slabs), `AllocateD3D12(D3D12ComputeEngine, ...)`, `AllocateMetal`, polymorphic `Allocate(IGpuEngine, ...)`, and element-offset `CopyFromHost` / `CopyToHost` / `CopyFromDevice` overloads.
- **Vulkan `HOST_CACHED` Bulk Download Optimization:** Added `VulkanDeviceBuffer.IsHostCached`, `VulkanDeviceBuffer.CopyFrom`, `VulkanContext.CopyDeviceBuffer`, and `VulkanEngine.CopyDeviceBuffer`; routed bulk (> 4 KB) uncached `HOST_VISIBLE` downloads through `DownloadViaStaging` (`HOST_CACHED`), speeding up 16 MB `CopyToHost` by `668x` on RTX 4060 (`1255.41 ms -> 1.88 ms`) and `105x` on Radeon 890M (`112.99 ms -> 1.07 ms`).
- **Direct3D 12 Transfer Context:** Added thread-safe `D3D12TransferContext` (`ConditionalWeakTable<ID3D12Device, D3D12TransferContext>`) and `D3D12ComputeEngine.CopyBuffer` + offset-aware `UploadBuffer`/`DownloadBuffer` overloads.
- **Unified `DeviceSync`:** Added `DeviceSync` (`Synchronize`, `SynchronizeAll`, `TrySynchronize`, `SynchronizeCuda`, `SynchronizeHip` using `hipDeviceSynchronize`, `SynchronizeVulkan`, `SynchronizeD3D12`, `SynchronizeMetal`, and `WaitForBuffer<T>`).
- **Multi-Arch COv5 `.hsaco` Utilities:** Added pure-C# `HsacoBundle` (`Inspect`, `TryInspect`, `ContainsTarget`, `TryGetTargetSlice`, `ExtractTargetElf`, `ValidateCov5` with COv6/error-303 detection, `CreateBundle`), `AmdRdnaEngine.InspectEmbeddedHsaco()`, `AmdRdnaEngine.LoadModuleForCurrentArch()`, and `HipDriver.TryCompileCov5WithHipRtc()`.
- **Wave 2 `Tensor`/`Vector` Staging Helpers:** Added `PinnedHostBuffer<T>`, `GpuMemoryCapabilities`, and `GpuBufferPool<T>`.
- **Native AOT & Trim Hardening:** Enabled `EnableTrimAnalyzer=true` and `EnableAotAnalyzer=true`, removed `using System.Reflection;` from `NativeDriverResolver.cs`, and verified `PublishAot=true` with zero IL/trim warnings.

## v1.5.0

- Upgraded `NativeDriverResolver` on Windows to prioritize `amdhip64_7.dll` and `amdhip64_6.dll` before legacy `amdhip64.dll` (and added `TryLoadHipLibrary`).
- Expanded `HipDriver` with Native AOT `[LibraryImport]` bindings for HIP contexts (`hipCtxCreate`, `hipCtxSetCurrent`, `hipCtxGetCurrent`, `hipCtxDestroy`, `hipCtxSynchronize`), HSACO modules (`hipModuleLoadData`, `hipModuleUnload`, `hipModuleGetFunction`, `hipModuleLaunchKernel`), events (`hipEventCreate`, `hipEventCreateWithFlags`, `hipEventRecord`, `hipEventSynchronize`, `hipEventElapsedTime`, `hipEventDestroy`), stream wait (`hipStreamWaitEvent`, `hipStreamCreateWithFlags`, `hipStreamQuery`), async transfers, `hipMemGetInfo`, and `hipDriverGetVersion`.
- Fixed HIP `hipDeviceAttribute_t` constants (`HIP_DEVICE_ATTRIBUTE_INTEGRATED = 16`, `HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 23`, `HIP_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 56`, `HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 61`, `HIP_DEVICE_ATTRIBUTE_WARP_SIZE = 87`, `HIP_DEVICE_ATTRIBUTE_GCN_ARCH_NAME = 10004`) and added `GetWarpSize`, `IsIntegratedApu`, `TryGetGcnArchName`, and safe dynamic `hiprtc` probing (`IsHipRtcAvailable`, `TryGetHipRtcVersion`, `TryCompileWithHipRtc`).
- Added `WarpSize` (default `32`) to `GpuDeviceInfo`.
- Upgraded `AmdRdnaEngine` to detect Wave32 vs Wave64, CDNA (`gfx90a`, `gfx942`, `gfx950`), and RDNA 4 (`gfx1200`, `gfx1201`), and added embedded 7-architecture Code Object V5 HSACO compute execution (`LoadModule`, `GetFunction`, `LaunchKernel`, real GPU `TestZeroCopyDirectAccess`, `BenchmarkWaveGemv`, and `BenchmarkFmaCompute`).

## v1.4.0

- Added `GpuDeviceType.AppleSiliconMetal = 8` and `GpuDeviceType.DirectMlNpu = 9`.
- Added pure C# Native AOT `LibraryImport` bindings in `MetalDriver` (`/usr/lib/libobjc.A.dylib` non-variadic typed `objc_msgSend` trampolines with 1-byte ObjC `BOOL` marshaling and `/System/Library/Frameworks/Metal.framework/Metal`), strictly guarded by `OperatingSystem.IsMacOS() || OperatingSystem.IsIOS()`.
- Added `IMetalRuntime`, `MetalComputeEngine` (`MTLStorageModeShared` zero-copy `GpuBuffer<T>` and `UnifiedMemoryBlock<T>`, runtime MSL compilation, pipeline caching, built-in `vector_add`, `elementwise_*`, `gemm_f32`, `softmax_f32`, and `layernorm_f32` kernels, Apple M1–M6 & A18 detection), and `GpuEngineFactory` Metal wiring.
- Upgraded `DirectMlDriver` and `DirectMlEngine` with `DirectMlGraphDelegate` (`GEMM`, `Convolution`, `ElementWiseAdd`, `ActivationRelu`, `ActivationGelu`, NPU/GPU adapter selection, and safe software fallback when `DirectML.dll` is absent).
- Added `MetalAndDirectMlBenchmarks` in `Glacier.Gpu.Benchmarks`.

## v1.3.0

- Fixed `VkPhysicalDeviceLimits` ABI (`uint` sizing `504B`/`824B`) and added Wave32/Subgroup, `VK_KHR_buffer_device_address` (BDA), and `VK_KHR_cooperative_matrix` capability probing (`F16`/`I8`).
- Added `VkPipelineCache`, `VulkanMegaArena` (2 MiB aligned slab sub-allocator), `DispatchComputeBda` zero-descriptor push-constant compute dispatch (with clean non-BDA descriptor-set fallback), and `VulkanCommandBatch`.
- Delivered `6,514x–7,893x` faster small-buffer allocation/free and `11.22x–25.65x` faster batched compute dispatch on Radeon 890M and RTX 4060.

## v1.2.2

- Aligned `Glacier.Compute` `1.1.2`, optimized CUDA/Vulkan dispatch paths, and streamlined CI.
