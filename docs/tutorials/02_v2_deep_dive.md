# Tutorial 02: Glacier.Gpu v2.1.0 Deep Dive

`Glacier.Gpu` `2.1.0` exposes bare-metal NVIDIA CUDA, AMD ROCm/HIP, Direct3D 12, DirectML, Vulkan 1.3, Apple Silicon Metal 4 (`MTLGPUFamilyApple11`), and AMD XDNA 2 NPUs (`XdnaNpuDriver`) directly from `.NET 10` through OS display and NPU drivers—without installing a multi-gigabyte vendor SDK just to allocate VRAM. This guide walks through unified `GpuBuffer<T>` slices, `CudaGraphExecutor` replay, `HsacoBundle` validation on AMD RDNA/CDNA, Vulkan arena allocation, and honest driver gating.

## 1. Unified `GpuBuffer<T>`, `GpuBufferPool<T>`, and `DeviceSync`

Allocate device buffers polymorphically against any initialized `IGpuEngine` via `GpuBuffer<T>.Allocate(engine, count)`, copy slices with element offsets (`CopyFromDevice`), and recycle power-of-two allocations via `GpuBufferPool<T>` so hot loops stop paying `cuMemAlloc` / `hipMalloc` taxes.

```csharp
using Glacier.Gpu.Common;
using Glacier.Gpu.Factory;

using IGpuEngine engine = GpuEngineFactory.CreateOptimalEngine();
using var pool = new GpuBufferPool<float>(engine);

using PinnedHostBuffer<float> host = PinnedHostBuffer<float>.AllocateOptimal(engine, 2048);
host.Span.Fill(3.5f);

GpuBuffer<float> devSrc = pool.Rent(2048);
GpuBuffer<float> devDst = pool.Rent(2048);
try
{
    devSrc.CopyFromHost(host.ReadOnlySpan);
    devDst.CopyFromDevice(devSrc, srcElementOffset: 256, dstElementOffset: 512, elementCount: 128);
    DeviceSync.WaitForBuffer(devDst);

    float[] readback = new float[128];
    devDst.CopyToHost(readback, srcElementOffset: 512);
}
finally
{
    pool.Return(devSrc);
    pool.Return(devDst);
}
```

When hardware is absent, `GpuEngineFactory.CreateOptimalEngine()` throws `PlatformNotSupportedException` instead of pretending your CPU just grew Tensor Cores. Use `TryCreateNvidiaEngine()`, `TryCreateAmdEngine()`, or `TryCreateVulkanEngine()` when optional probing is what you want.

## 2. NVIDIA CUDA Graphs (`CudaGraphExecutor`) and `PersistentRingBuffer`

Kernel launch overhead dominates small-batch GPU workloads under WDDM. `CudaGraphExecutor` captures a sequence of CUDA launches onto a dedicated non-blocking stream (`CU_STREAM_NON_BLOCKING`) and replays the full DAG with a single `cuGraphLaunch` call.

```csharp
using Glacier.Gpu.Engines;

using var nvidia = GpuEngineFactory.TryCreateNvidiaEngine();
if (nvidia != null)
{
    using var graph = new CudaGraphExecutor(nvidia);
    graph.Execute(stream =>
    {
        // Enqueue CUDA driver launches or fork/join child streams on `stream`
    }, synchronize: true);

    // Subsequent iterations update device inputs in-place and replay without re-capture
    graph.Replay(synchronize: true);
}
```

For microsecond-latency vector ops (`TaskOpCode.VectorAdd`, `TaskOpCode.VectorFma`), `PersistentRingBuffer` issues 64-byte `GpuWorkTask` descriptors via lock-free sequence leases. Call `ring.Shutdown()` before disposal so the persistent worker exits cleanly before host-pinned slots vanish.

## 3. AMD ROCm/HIP Code Object V5 (`AmdRdnaEngine` & `HsacoBundle`)

On Windows `amdhip64*.dll`, loading a Code Object V6 (`COv6`) binary fails with HIP error `303` (`hipErrorSharedObjectInitFailed`)—an error code whose brevity somehow makes it more insulting. `HsacoBundle.TryInspect` and `HsacoBundle.ValidateCov5` catch COv6 mismatches before `hipModuleLoadData` sees them:

```csharp
using Glacier.Gpu.Compilation;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;

using var amd = new AmdRdnaEngine();
if (HipDriver.IsAvailable())
{
    amd.Initialize();
    Console.WriteLine($"{amd.DeviceInfo.Architecture} | Wave{amd.DeviceInfo.WarpSize} | gcn={amd.GcnArchName}");

    HsacoBundleInfo? info = AmdRdnaEngine.InspectEmbeddedHsaco();
    if (info is not null)
    {
        Console.WriteLine($"Bundle entries: {info.Entries.Count}");
    }
    DeviceSync.SynchronizeHip();
}
```

Notice `DeviceSync.SynchronizeHip()` (`hipDeviceSynchronize`): prefer it over `HipDriver.CtxSynchronize()` on Windows `amdhip64*.dll`.

## 4. Vulkan Mega-Arenas & DirectML Graphs

`VulkanEngine` exposes `VulkanMegaArena` sub-allocations (`GpuBuffer<T>.FromVulkanSlice`) for large scratch pools without hitting driver `maxMemoryAllocationCount` limits (typically 4,096 allocations on Windows). `DirectMlGraphDelegate` builds fused GEMM/activation operator graphs targeting NPU or GPU adapters (`DirectMlAdapterPreference.AutoNpuFirst`).

## 5. Debugging Pitfalls

- **Capturing CUDA Graphs on the legacy null stream:** CUDA rejects capture on stream `0`. Always pass `CudaGraphExecutor.StreamHandle` or let `CudaGraphExecutor` create its own `CU_STREAM_NON_BLOCKING` stream.
- **Calling `GpuEngineFactory.CreateOptimalEngine()` in driverless CI:** Wrap live GPU tests in `[Trait("Hardware", "Gpu")]` so `--filter "Hardware!=Gpu"` passes cleanly without drivers.
- **Forgetting `graph.Invalidate()` after reallocating buffers:** Replaying a captured CUDA Graph against freed device pointers fails loudly if you are lucky and silently corrupts state if you are not.
- **Assuming `MetalComputeEngine` runs native shaders on Windows/Linux:** `MetalComputeEngine` executes native Metal 4 / MSL pipelines on `osx-arm64` Apple Silicon; pass an `IMetalRuntime` mock in cross-platform Windows/Linux CI tests.

## Next Step

Verify non-hardware contract tests across `Glacier.Gpu` in Release mode:

```powershell
dotnet test Glacier.Gpu.slnx -c Release -p:NuGetAudit=false --filter "Hardware!=Gpu"
```
