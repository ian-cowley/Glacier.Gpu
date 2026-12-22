# Glacier.Gpu User Manual

## Contents

1. [Requirements & Installation](#1-requirements--installation)
2. [Hardware Discovery (`GpuEngineFactory`)](#2-hardware-discovery-gpuenginefactory)
3. [Unified `GpuBuffer<T>`, `DeviceSync` & Staging Pools](#3-unified-gpubuffert-devicesync--staging-pools)
4. [NVIDIA CUDA, Ring Buffer & CUDA Graphs](#4-nvidia-cuda-ring-buffer--cuda-graphs)
5. [AMD HIP Unified Memory & `HsacoBundle` (`AmdRdnaEngine`)](#5-amd-hip-unified-memory--hsacobundle-amdrdnaengine)
6. [Direct3D 12 Compute & DirectML](#6-direct3d-12-compute--directml)
7. [Vulkan 1.3 Compute (`VulkanEngine`)](#7-vulkan-13-compute-vulkanengine)
8. [Heterogeneous Co-Execution & Kernel Compilation](#8-heterogeneous-co-execution--kernel-compilation)
9. [Troubleshooting & Building](#9-troubleshooting--building)

---

## 1. Requirements & Installation

```bash
dotnet add package Glacier.Gpu
```

- **Target framework:** `.NET 10` (`net10.0`), `<IsAotCompatible>true</IsAotCompatible>`, `<AllowUnsafeBlocks>true</AllowUnsafeBlocks>`.
- **Drivers:** Uses OS display and NPU drivers (`nvcuda.dll` / `libcuda.so.1`, `amdhip64*.dll` / `libamdhip64.so`, `d3d12.dll`, `vulkan-1.dll` / `libvulkan.so.1`, macOS `Metal.framework` + `libobjc.A.dylib`, and AMD XDNA 2 `xrt_coreutil.dll` / `libxrt_coreutil.so.2` + Linux `/dev/accel/accel*`). No external CUDA Toolkit or ROCm SDK install is required; `NativeDriverResolver.EnsureRegistered()` configures cross-platform native library search paths automatically.

---

## 2. Hardware Discovery (`GpuEngineFactory`)

Check hardware availability flags (`HasNvidiaGpu`, `HasAmdGpu`, `HasDirectMl`, `HasIntelGpu`, `HasD3D12`, `HasVulkan`, `HasAmdD3D12`) or create engines automatically:

```csharp
using Glacier.Gpu.Common;
using Glacier.Gpu.Factory;

using IGpuEngine engine = GpuEngineFactory.CreateOptimalEngine();
Console.WriteLine($"Device: {engine.DeviceInfo.DeviceName}");
Console.WriteLine($"Arch:   {engine.DeviceInfo.Architecture}");
Console.WriteLine($"Units:  {engine.DeviceInfo.ComputeUnitsOrSms}");
Console.WriteLine($"VRAM:   {engine.DeviceInfo.TotalMemoryBytes / (1024 * 1024)} MB");
```

Explicit factory helpers return `null` when a backend is unavailable: `TryCreateNvidiaEngine()`, `TryCreateAmdEngine()`, `TryCreateD3D12Engine(adapterIndex: -1)`, `TryCreateIntelEngine()`, `TryCreateDirectMlEngine(adapterIndex: -1)`, `TryCreateVulkanEngine()`, and `TryCreateHeterogeneousEngine()`.

---

## 3. Unified `GpuBuffer<T>`, `DeviceSync` & Staging Pools

In `v2.1.0`, `GpuBuffer<T>` supports full `CopyFromHost`, `CopyToHost`, `CopyFromDevice`, and element-offset slice transfers across CUDA, AMD HIP, Vulkan, Direct3D 12, and Apple Metal 4:

```csharp
using Glacier.Gpu.Common;
using Glacier.Gpu.Factory;

using IGpuEngine engine = GpuEngineFactory.CreateOptimalEngine();
GpuMemoryCapabilities caps = GpuMemoryCapabilities.FromEngine(engine);

using var host = PinnedHostBuffer<float>.AllocateOptimal(engine, 4096);
host.Span.Fill(2.5f);

using var devA = GpuBuffer<float>.Allocate(engine, 4096);
using var devB = GpuBuffer<float>.Allocate(engine, 4096);

devA.CopyFromHost(host.ReadOnlySpan);
devB.CopyFromDevice(devA, srcElementOffset: 128, dstElementOffset: 256, elementCount: 64);
DeviceSync.WaitForBuffer(devB);

float[] slice = new float[64];
devB.CopyToHost(slice, srcElementOffset: 256);

// Reuse power-of-two device buffers across iterations
using var pool = new GpuBufferPool<float>(engine);
GpuBuffer<float> scratch = pool.Rent(1000); // allocates 1024-element bucket
pool.Return(scratch);
```

- **Backend Factories:** `GpuBuffer<T>.AllocateCuda`, `AllocateHip`, `AllocateVulkan`, `FromVulkanSlice` (wraps `VulkanMegaArena` slices at their slab offset), `AllocateD3D12` (both `ID3D12Device` and `D3D12ComputeEngine` overloads), `AllocateMetal`, and polymorphic `Allocate(IGpuEngine, ...)`.
- **Synchronization (`DeviceSync`):** Use `DeviceSync.Synchronize(engine)`, `DeviceSync.SynchronizeAll(...)`, `DeviceSync.WaitForBuffer(buf)`, or backend-specific helpers (`SynchronizeCuda`, `SynchronizeHip` via `hipDeviceSynchronize`, `SynchronizeVulkan`, `SynchronizeD3D12`, `SynchronizeMetal`).

---

## 4. NVIDIA CUDA, Ring Buffer & CUDA Graphs

### `NvidiaSassEngine` & `GpuBuffer<T>`

```csharp
using Glacier.Gpu.Common;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;

if (!CuDriver.IsAvailable()) return;

using var nvidia = new NvidiaSassEngine();
nvidia.Initialize();

using var dA = GpuBuffer<float>.AllocateCuda(1024);
dA.CopyFromHost(new float[1024]);
```

### `PersistentRingBuffer` & `GpuWorkTask`

`PersistentRingBuffer` pairs host-pinned `GpuWorkTask` slots (64 bytes each) with atomic turn-lease sequences (`capacity` must be a power of two):

```csharp
using Glacier.Gpu.Engines;
using Glacier.Gpu.RingBuffer;

PersistentRingBuffer ring = nvidia.GetOrCreateRingBuffer(threadCount: 1024);
uint seq = ring.Enqueue(TaskOpCode.VectorAdd, elementCount: 256, bufA, bufB, bufC, scalar: 1.0f);
ring.SubmitAndWait(TaskOpCode.VectorAdd, elementCount: 256, bufA, bufB, bufC, timeoutMs: 5000);
ring.Shutdown();
```

Supported `TaskOpCode` operations include `VectorAdd`, `VectorFma`, and `Shutdown`. Call `ring.Shutdown()` before disposal so the persistent worker exits cleanly.

### Multi-Stream `CudaGraphExecutor`

Capture recurring CUDA kernel sequences once and replay via `cuGraphLaunch`:

```csharp
using var graph = new CudaGraphExecutor(nvidia);

graph.Execute(stream =>
{
    // Launch kernels or fork/join auxiliary streams (ForkStream / JoinStream)
}, synchronize: true);

// Replay captured graph once device buffer contents are updated
graph.Replay(synchronize: true);
```

If graph capture fails on a driver/sequence, `CudaGraphExecutor` sets `IsFallbackActive = true` (`LastCaptureError` populated) and falls back automatically to direct stream execution. Call `Invalidate()` whenever buffer pointers or shapes change.

---

## 5. AMD HIP Compute, Unified Memory & `HsacoBundle` (`AmdRdnaEngine`)

`AmdRdnaEngine` initializes AMD HIP (`amdhip64_7.dll` / `amdhip64_6.dll` / `amdhip64.dll` / `libamdhip64.so`). It detects RDNA (`Wave32`) and CDNA (`Wave64`) architectures (`WarpSize` and `GcnArchName`). It also allocates host-mapped unified buffers, loads HSACO modules, and dispatches compute kernels:

```csharp
using Glacier.Gpu.Common;
using Glacier.Gpu.Engines;

using var amd = new AmdRdnaEngine();
amd.Initialize();
Console.WriteLine($"{amd.DeviceInfo.Architecture} | Wave{amd.DeviceInfo.WarpSize} | gcnArch={amd.GcnArchName}");

// 1. Run builtin HSACO zero-copy verification kernel on GPU
var (roundTripUs, verified) = amd.TestZeroCopyDirectAccess();
Console.WriteLine($"Zero-Copy Kernel: {roundTripUs:F2} us (verified={verified})");

// 2. Allocate host-mapped unified memory or load custom HSACO modules
using UnifiedMemoryBlock<float> block = amd.AllocateZeroCopy<float>(4096);
block.Span.Fill(1.25f);
```

- Use `LoadModule`, `LoadModuleForCurrentArch`, `GetFunction`, `LaunchKernel`, and `UnloadModule` to run custom Code Object V5 HSACO modules on RDNA (`gfx1100`–`gfx1201`) or CDNA (`gfx90a`–`gfx950`) devices.
- Inspect and validate multi-arch `__CLANG_OFFLOAD_BUNDLE__` blobs in pure C# via `HsacoBundle.Inspect`, `HsacoBundle.ValidateCov5` (catches COv6 binaries that trigger error `303` on Windows `amdhip64*.dll`), `HsacoBundle.ExtractTargetElf`, `HsacoBundle.CreateBundle`, and `AmdRdnaEngine.InspectEmbeddedHsaco()`.
- Call `HipDriver.IsHipRtcAvailable()` before `HipDriver.TryCompileCov5WithHipRtc(...)` or `HipDriver.TryCompileWithHipRtc(...)` when probing for optional runtime `hiprtc` compilation.
- On Windows `amdhip64*.dll`, call `amd.Synchronize()` / `DeviceSync.SynchronizeHip()` (`hipDeviceSynchronize()`) or `HipDriver.StreamSynchronize()` instead of `HipDriver.CtxSynchronize()`.

---

## 6. Direct3D 12 Compute & DirectML

### `D3D12ComputeEngine`

```csharp
using Glacier.Gpu.Common;
using Glacier.Gpu.Engines;

using var d3d12 = new D3D12ComputeEngine(adapterIndex: -1);
d3d12.Initialize();

using UnifiedMemoryBlock<float> zeroCopy = d3d12.AllocateZeroCopy<float>(4096);
using var devBuf = d3d12.AllocateDeviceBuffer(4096 * sizeof(float));
d3d12.UploadBuffer<float>(devBuf, zeroCopy.ReadOnlySpan);
// Dispatch custom shaders via d3d12.DispatchHlsl(...) or d3d12.DispatchPrecompiledShader(...)
d3d12.DownloadBuffer<float>(devBuf, zeroCopy.Span);
```

- Inspect WDDM adapters directly via `DirectMlDriver.GetAdapters()` (`DxgiAdapterInfo`) or `DirectMlEngine`.
- Build and execute operator graphs across NPU/GPU adapters or software fallback using `DirectMlGraphDelegate`:
  ```csharp
  using Glacier.Gpu.Drivers;
  using Glacier.Gpu.Engines;

  var graph = DirectMlGraphDelegate.CreateBuilder()
      .AddInput("x", 4, 16)
      .AddInput("w", 16, 8)
      .AddGemm("x", "w", "y")
      .AddActivationRelu("y", "out")
      .Build("out");

  using var dml = new DirectMlGraphDelegate(DirectMlAdapterPreference.AutoNpuFirst, allowSoftwareFallback: true);
  using var compiled = dml.Compile(graph);
  var outputs = compiled.Execute(inputs);
  ```
- `D3D12ComputeEngine.GetOrCreateRingBuffer` throws `NotSupportedException`; use `DispatchHlsl`, `DispatchPrecompiledShader`, or `MeasureCommandListDispatchLatency` instead.

### Apple Silicon Metal 4 (`osx-arm64` M1–M6 & A18, `MTLGPUFamilyApple11`)

`MetalDriver` and `MetalComputeEngine` bind directly to `/usr/lib/libobjc.A.dylib` and `/System/Library/Frameworks/Metal.framework/Metal` on `osx-arm64`, compiling MSL shaders at runtime via `newLibraryWithSource:options:error:` and executing over zero-copy `MTLResourceStorageModeShared` Unified Memory (`133.75 GB/s` measured on Apple M6 `192 MiB` `vector_add`):

1. Check availability with `GpuEngineFactory.HasMetal` or create `MetalComputeEngine`:
   ```csharp
   using var metal = GpuEngineFactory.TryCreateMetalEngine();
   if (metal != null)
   {
       using var a = metal.AllocateSharedBuffer<float>([1f, 2f, 3f, 4f]);
       using var b = metal.AllocateSharedBuffer<float>([10f, 20f, 30f, 40f]);
       using var c = metal.AllocateSharedBuffer<float>(4);
       metal.DispatchVectorAdd(a, b, c, 4);
   }
   ```
2. On Windows and Linux CI hosts without Apple frameworks, pass an `IMetalRuntime` test double to `new MetalComputeEngine(testRuntime)` to verify MSL pipeline caching and buffer dispatch lifecycles deterministically.

### AMD XDNA 2 NPU (`XdnaNpuDriver` — XRT C API & Linux `amdxdna`)

`XdnaNpuDriver` probes AMD Ryzen AI (AIE2P / XDNA 2) NPUs across Windows (`xrt_coreutil.dll`) and Linux (`libxrt_coreutil.so.2` plus direct `/dev/accel/accelN` `DRM_IOCTL_AMDXDNA_GET_INFO` ioctls), degrading cleanly without throwing when NPU drivers are absent:

```csharp
using Glacier.Gpu.Drivers;

XdnaProbeSnapshot snap = XdnaNpuDriver.Probe(deviceIndex: 0);
Console.WriteLine(snap.DiagnosticSummary);
```

When managing XRT kernel runs directly (`RunOpen`, `RunStart`, `RunWaitFor`), check `XdnaNpuDriver.IsSafeToCloseRunHandle(state)` or call `XdnaNpuDriver.TryCloseRunSafely(runHandle, state)` so in-flight or timed-out `xrtRunHandle` instances are never destroyed prematurely.

---

## 7. Vulkan 1.3 Compute (`VulkanEngine`)

### Capability Probing (`Wave32`, `CoopMatrix`, `BDA`, `dp4a`)

`VulkanContext` and `VulkanEngine` probe physical device features and subgroup limits at initialization (`VkPhysicalDeviceLimits` `504B`/`824B` aligned):

```csharp
using Glacier.Gpu.Engines;

if (!VulkanContext.IsSupported) return;

using var vk = new VulkanEngine(deviceOrdinal: 0);
vk.Initialize();

Console.WriteLine(
    $"Sg={vk.SubgroupSize} [{vk.MinSubgroupSize}..{vk.MaxSubgroupSize}], " +
    $"ReqSg32={vk.SupportsRequiredSubgroupSize32}, Shuffle={vk.SupportsSubgroupShuffle}, " +
    $"BDA={vk.SupportsBufferDeviceAddress}, dp4a={vk.SupportsIntegerDotProduct}, " +
    $"CoopMat(F16={vk.HasCooperativeMatrixF16}, I8={vk.HasCooperativeMatrixI8})");
```

### `VulkanMegaArena` (2 MiB Slab Sub-Allocator)

Allocate many small buffers out of `2 MiB`-aligned (`HugePageAlignment`) slabs (`DefaultSlabBytes = 64 MiB`) instead of issuing per-buffer `vkAllocateMemory` calls:

```csharp
using VulkanMegaArena arena = vk.CreateMegaArena(
    defaultSlabBytes: VulkanMegaArena.DefaultSlabBytes,
    preferHostMapped: true,
    hostCached: false);

VulkanBufferSlice sliceA = arena.AllocateBytes(4096 * sizeof(float));
sliceA.AsSpan<float>().Fill(1.0f);
// Read sliceA.DeviceAddress for BDA push-constant kernels; call arena.Reset() to reclaim all slabs.
```

### BDA Zero-Descriptor Dispatch & `VulkanCommandBatch`

When `vk.SupportsBufferDeviceAddress` is `true`, compile zero-descriptor-set pipelines and pass `ulong DeviceAddress` pointers in push constants (or fall back cleanly to descriptor sets via `TryCreateBdaComputePipeline` + `CreateComputePipeline`):

```csharp
if (vk.TryCreateBdaComputePipeline(spirvBytes, pushConstantBytes: 24, out VulkanComputePipeline? bdaPipe, requiredSubgroupSize: 32))
{
    using (bdaPipe)
    using (var batch = new VulkanCommandBatch(vk.Context))
    {
        batch.Begin();
        batch.DispatchBda(bdaPipe!, pushStruct, groupCountX: 64);
        batch.BarrierCompute();
        batch.DispatchBda(bdaPipe!, pushStruct, groupCountX: 64);
        batch.End();
        batch.SubmitAndWait();
    }
}
else
{
    using VulkanDeviceBuffer devBuf = vk.AllocateDeviceBuffer<float>(hostWeights);
    using VulkanComputePipeline pipe = vk.CreateComputePipeline(spirvBytes, storageBufferCount: 3, pushConstantBytes: 4);
    vk.DispatchCompute(pipe, [devBufA, devBufB, devBufOut], groupCountX: 64);
    vk.Synchronize();
}
```

Use `UploadViaStaging` and `DownloadViaStaging` to copy between host memory and pure `DEVICE_LOCAL` buffers through `VulkanContext`'s reusable staging buffer (up to `DefaultMaxStagingBytes = 32 MB`). All Vulkan pipelines share an internal `VkPipelineCache`.

---

## 8. Heterogeneous Co-Execution & Kernel Compilation

### `HeterogeneousEngine`

Runs concurrent compute on an initialized `NvidiaSassEngine` alongside `AmdRdnaEngine` (`RunConcurrentWorkload(nvElements, amdSizeMb)`). Throws `PlatformNotSupportedException` during `Initialize()` if either driver is missing.

### Custom PTX & `Glacier.Compute` Bridge

- **`KernelCompiler.CompileOrPreparePtx(ptxCode, targetArch: "sm_89")`:** Locates `ptxas.exe` via `LocatePtxas()` when installed to precompile SASS cubins, or normalizes PTX directives for driver JIT.
- **`KernelCache.GetOrCompile(arch, name, ptx)`:** Caches compiled modules by architecture and kernel name alongside built-in `KernelSources` (`VectorAddPtx`, `VectorFmaPtx`, `PersistentWorkerPtx`, `ArgmaxReductionPtx`).
- **`GlacierComputeBridge`:** Exposes `CreatePtxBuilder`, `CreateBytecodeBuilder`, `CreateSpirvEmitter`, `CompileSpirV`, `ValidateSpirV`, `PackagePrecompiledDxbc`, and `CreateSlabAllocator`.

---

## 9. Troubleshooting & Building

- **Windows WDDM TDR resets (`DXGI_ERROR_DEVICE_REMOVED`):** Windows resets display GPUs if a compute dispatch runs continuously past ~2 seconds. Keep dispatches bounded, call `ringBuffer.Shutdown()` before exit, or use a secondary compute-only device.
- **SpinWait timeouts:** If `PersistentRingBuffer.SubmitAndWait` throws `TimeoutException`, confirm device buffer addresses are valid and `ringBuffer.Shutdown()` has not already stopped the worker.

```bash
dotnet build Glacier.Gpu.slnx -c Release
dotnet test Glacier.Gpu.slnx -c Release --no-build
```
