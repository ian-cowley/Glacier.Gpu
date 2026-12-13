# Glacier.Gpu Architecture

## 1. Subsystem Overview

```text
Glacier.Gpu
├── Factory/       GpuEngineFactory capability probes and adapter selection
├── Common/        IGpuEngine, GpuDeviceInfo, GpuBuffer<T>, UnifiedMemoryBlock<T>
├── Drivers/       Native AOT bindings: CuDriver, HipDriver, VulkanDriver, MetalDriver, IMetalRuntime, DirectMlDriver, NativeDriverResolver
├── Compilation/   KernelCompiler (ptxas / PTX JIT), KernelCache, KernelSources, GlacierComputeBridge
├── RingBuffer/    PersistentRingBuffer (Vyukov sequence turn lease) and 64-byte GpuWorkTask
└── Engines/       NvidiaSassEngine, CudaGraphExecutor, AmdRdnaEngine, D3D12ComputeEngine,
                   DirectMlEngine, DirectMlGraphDelegate, MetalComputeEngine, VulkanContext/VulkanEngine,
                   VulkanMegaArena, VulkanCommandBatch, HeterogeneousEngine
```

---

## 2. Direct Driver Bindings & Constraints

1. **Zero C++ SDK Redistributables:** `CuDriver` (`nvcuda.dll` / `libcuda.so.1`), `HipDriver` (`amdhip64_7.dll` / `amdhip64_6.dll` / `amdhip64.dll` / `libamdhip64.so`), and `VulkanDriver` bind directly to installed display drivers. None require `cudart64.dll` or `hiprtc` at runtime (`IsHipRtcAvailable()` probes `hiprtc` safely as an optional feature).
2. **Windows HIP Runtime Resolution & Code Object V5:** On Windows, `NativeDriverResolver` prioritizes `amdhip64_7.dll` and `amdhip64_6.dll` before `amdhip64.dll`. The embedded `glacier_gpu_kernels.hsaco` bundle uses `-mcode-object-version=5`. It targets Wave32 RDNA (`gfx1100`, `gfx1150`, `gfx1200`, `gfx1201`) and Wave64 CDNA (`gfx90a`, `gfx942`, `gfx950`) without `hipErrorSharedObjectInitFailed (303)`.
3. **Windows HIP Synchronization & Attribute ABI:** `HipDriver` uses ROCm `hipDeviceAttribute_t` indices (`Integrated = 16`, `ComputeCapabilityMajor = 23`, `MaxThreadsPerBlock = 56`, `ComputeCapabilityMinor = 61`, `MultiprocessorCount = 63`, `WarpSize = 87`). Windows `amdhip64*.dll` returns `hipErrorNotSupported (801)` for `hipCtxSynchronize`, so `AmdRdnaEngine.Synchronize()` calls `hipDeviceSynchronize()`.
4. **Windows Isolation:** `D3D12ComputeEngine` isolates `Vortice.Direct3D12` and `DXGI` calls behind `[SupportedOSPlatform("windows")]` and `[MethodImpl(MethodImplOptions.NoInlining)]` boundaries. This lets the assembly load on Linux without missing-DLL errors.
5. **Engine Boundaries:**
   - `AmdRdnaEngine` supports HIP zero-copy host-mapped memory (`hipHostMalloc`), `hipMemcpy` DMA, and HSACO module loading (`LoadModule` / `GetFunction` / `LaunchKernel`). It also reports Wave32/Wave64 (`GpuDeviceInfo.WarpSize`) and executes compute kernels (`TestZeroCopyDirectAccess`, `BenchmarkWaveGemv`, `BenchmarkFmaCompute`).
   - `D3D12ComputeEngine` submits WDDM command lists (`GetOrCreateRingBuffer` throws `NotSupportedException`, and `DeviceInfo.SupportsPersistentRingBuffer` is `false`).

---

## 3. Persistent Ring Buffer & Cacheline Isolation (`PersistentRingBuffer`)

`PersistentRingBuffer` exchanges 64-byte `GpuWorkTask` descriptors mapped into both host virtual memory and GPU address space (`CU_MEMHOSTALLOC_DEVICEMAP`):

- **Task Descriptor (`GpuWorkTask`):** Exact 64-byte layout containing `TaskId`, `OpCode`, `ElementCount`, `Status`, `BufferA..D`, `Scalar`, `Flags`, and reserved padding.
- **MPMC Turn Lease:** Multi-threaded CPU producers reserve sequence IDs atomically via `Interlocked.Increment`, wait for `_slotSequences[slot]` (`CacheLineStride = 8` longs = 64 bytes per slot to avoid false sharing), issue `Sse.StoreFence()`, and publish `Status = 0` / `TaskId`.
- **GPU Consumer:** The persistent CUDA worker polls host-mapped slots via acquire loads (`ld.acquire.sys.global`), broadcasts task parameters across the CTA, runs the warp loop, and publishes completion (`st.release.sys.global`).

---

## 4. CUDA Graph Replay & Vulkan Staging Heuristics

### `CudaGraphExecutor`

Captures repeating kernel chains on non-blocking CUDA streams using `cuStreamBeginCapture_v2` / `cuGraphInstantiate` and replays them through a single `cuGraphLaunch` (`28.75 us` vs `162.30 us` for a 16-kernel chain on RTX 4060 Laptop). Multi-stream fork/join patterns synchronize via `ForkStream` and `JoinStream` events, and capture failures fall back to direct stream execution.

### `VulkanContext` Memory Topology, Capability Probing & `v1.3.0` Execution Path

`VulkanContext` reads `VkPhysicalDeviceLimits` (`504B`/`824B` `uint`-aligned struct layout) and probes Vulkan 1.3 subgroup and extension features:

- **Capability Probing:** Exposes `SubgroupSize`, `MinSubgroupSize`, `MaxSubgroupSize`, `SupportsRequiredSubgroupSize32` (`VK_EXT_subgroup_size_control`), `SupportsSubgroupShuffle`, `SupportsBufferDeviceAddress` (`VK_KHR_buffer_device_address`), `SupportsIntegerDotProduct` (`dp4a`), `HasCooperativeMatrix`, `HasCooperativeMatrixF16`, and `HasCooperativeMatrixI8` (`VK_KHR_cooperative_matrix`).
- **Staging Selection:** When `MaxDeviceLocalHeapBytes > 2 * MaxHostVisibleDeviceLocalHeapBytes` (such as discrete GPUs behind a 256 MB BAR or D3D12-wrapped adapters reporting `0 MB` host-visible `DEVICE_LOCAL`), `PreferDeviceLocalStaging` becomes `true` and weight uploads copy through a reusable staging buffer (clamped between `DefaultMinStagingBytes = 4 MB` and `DefaultMaxStagingBytes = 32 MB`) via `vkCmdCopyBuffer`. On unified-memory APUs where host-visible VRAM equals total VRAM, buffers map directly without staging copies (`PreferDeviceLocalStaging = false`).
- **`VulkanMegaArena` & `VulkanBufferSlice`:** Sub-allocates `2 MiB`-aligned (`HugePageAlignment`) slices from `64 MiB` (`DefaultSlabBytes`) slabs, eliminating per-buffer `vkCreateBuffer`/`vkAllocateMemory`/`vkMapMemory` calls and GTT/VRAM page-table fragmentation.
- **Zero-Descriptor BDA Dispatch & `VulkanCommandBatch`:** `CreateBdaComputePipeline` / `TryCreateBdaComputePipeline` compile `VkPipelineCache`-cached pipelines with zero descriptor sets (`UsesBufferDeviceAddress = true`), passing `ulong DeviceAddress` values via push constants (`DispatchComputeBda`) with clean descriptor-set fallback when BDA is absent. `VulkanCommandBatch` records multiple BDA or indirect dispatches separated by `BarrierCompute()`, `BarrierHostRead()`, or `BarrierTransferToCompute()` into a single reusable command buffer and fence (`SubmitAndWait`).

---

## 5. Apple Silicon Metal (`MetalDriver`, `IMetalRuntime`, `MetalComputeEngine` — experimental, not yet run on Apple hardware)

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {
  'background': '#0f1014',
  'primaryColor': '#181a20',
  'primaryTextColor': '#e5e7eb',
  'primaryBorderColor': '#06b6d4',
  'lineColor': '#8b93a3',
  'secondaryColor': '#131419',
  'tertiaryColor': '#1e2028',
  'fontFamily': 'Inter, Segoe UI, sans-serif'
}}}%%
flowchart LR
    Engine["MetalComputeEngine (IGpuEngine)"] --> Runtime["IMetalRuntime (Native or Mock)"]
    Runtime -->|macOS / iOS Guard| Driver["MetalDriver (LibraryImport libobjc + Metal.framework)"]
    Engine -->|MTLStorageModeShared| UMA["Zero-Copy GpuBuffer / UnifiedMemoryBlock"]
    Engine -->|Runtime MSL Compile| PSO["Cached MTLComputePipelineState"]
    Engine -->|Encode & Submit| Queue["MTLCommandQueue -> CommandBuffer -> ComputeEncoder"]

    style Engine fill:#181a20,stroke:#06b6d4,color:#e5e7eb
    style UMA fill:#131419,stroke:#0891b2,color:#e5e7eb
    style Driver fill:#1e2028,stroke:#8b5cf6,color:#e5e7eb
    style Queue fill:#181a20,stroke:#06b6d4,color:#e5e7eb
```

- **ARM64 / x64 ABI Safety:** `MetalDriver` calls `objc_msgSend` exclusively through non-variadic typed `[LibraryImport]` trampolines with 1-byte `byte` marshaling for Objective-C `BOOL` and `nuint`/`nint` sizing (`MTLSize`), guarded behind `OperatingSystem.IsMacOS() || OperatingSystem.IsIOS()` and `[MethodImpl(MethodImplOptions.NoInlining)]`.
- **Zero-Copy UMA & Mockability:** `MetalComputeEngine` allocates `MTLStorageModeShared` buffers mapped into both CPU `Span<T>` and GPU `MTLBuffer` handles, and accepts `IMetalRuntime` so full dispatch and lifecycle paths execute deterministically in CI on Windows/Linux.

---

## 6. DirectML NPU & Graph Delegate (`DirectMlGraphDelegate`)

- `DirectMlDriver` classifies NPU adapters (Qualcomm Hexagon, Intel AI Boost, AMD XDNA / Ryzen AI) via `IsNpuDescription` and selects targets with `DirectMlAdapterPreference` (`AutoNpuFirst`, `NpuOnly`, `GpuOnly`, `ExplicitIndex`).
- `DirectMlGraphBuilder` validates shapes for `Gemm`, `Convolution` (NCHW with stride, padding, dilation, groups), `ElementWiseAdd` (broadcast), `ActivationRelu`, and `ActivationGelu`, compiling via `DirectMlGraphDelegate` with automatic `SoftwareFallback` when `DirectML.dll` is absent.
