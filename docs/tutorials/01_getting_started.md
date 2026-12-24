# Getting Started with Glacier.Gpu

This guide walks through installing `Glacier.Gpu`, probing local GPU adapters without a CUDA Toolkit or C++ runtime, and allocating a zero-copy unified memory buffer.

## Prerequisites

- [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0) or newer
- A supported display or compute driver on your host:
  - Windows: Direct3D 12, DirectML, NVIDIA CUDA (`nvcuda.dll`), AMD HIP (`amdhip64.dll`), or Vulkan (`vulkan-1.dll`)
  - Linux: NVIDIA CUDA (`libcuda.so.1`), AMD HIP (`libamdhip64.so`), or Vulkan (`libvulkan.so.1`)
  - macOS (`osx-arm64`): Apple Silicon Metal 4 (`MetalComputeEngine`, M1–M6 / `MTLGPUFamilyApple11`)

## Step 1: Add the Package

```bash
dotnet new console -n GpuQuickStart
cd GpuQuickStart
dotnet add package Glacier.Gpu
```

## Step 2: Probe Adapters & Allocate Zero-Copy Memory

Replace `Program.cs` with the following snippet:

```csharp
using Glacier.Gpu.Common;
using Glacier.Gpu.Engines;
using Glacier.Gpu.Factory;

// 1. Discover hardware and select the optimal execution engine
using IGpuEngine engine = GpuEngineFactory.CreateOptimalEngine();
Console.WriteLine($"Active GPU: {engine.DeviceInfo.DeviceName} ({engine.DeviceInfo.Architecture})");

// 2. Allocate a unified device buffer on any supported backend (CUDA, HIP, Vulkan, D3D12, or Metal)
using PinnedHostBuffer<float> host = PinnedHostBuffer<float>.AllocateOptimal(engine, 1024);
host.Span.Fill(2.0f);

using GpuBuffer<float> gpu = GpuBuffer<float>.Allocate(engine, 1024);
gpu.CopyFromHost(host.ReadOnlySpan);
DeviceSync.WaitForBuffer(gpu);

// 3. Allocate host-mapped zero-copy memory on Direct3D 12 when on Windows
using var d3d = GpuEngineFactory.TryCreateD3D12Engine();
if (d3d != null)
{
    using UnifiedMemoryBlock<float> block = d3d.AllocateZeroCopy<float>(1024);
    block.Span.Fill(1.0f);
    Console.WriteLine($"Zero-copy VA: 0x{block.DevicePointer:X16}");
}
```

Run it with `dotnet run -c Release`.

## Step 3: Run the Sample & Hardware Tests

From a clone of `Glacier.Gpu`, inspect live multi-vendor adapter discovery, persistent ring dispatch, and zero-copy measurements:

```bash
dotnet run -c Release --project samples/Glacier.Gpu.Demo/Glacier.Gpu.Demo.csproj
dotnet test Glacier.Gpu.slnx -c Release
```

## Next Steps

- Continue to [Tutorial 02: Glacier.Gpu v2.1.0 Deep Dive](02_v2_deep_dive.md) for `GpuBufferPool<T>`, `CudaGraphExecutor`, `HsacoBundle` COv5 validation, `VulkanMegaArena`, Apple Metal 4 UMA, and `XdnaNpuDriver`.
- Read the [User Manual](../manual.md) for `PersistentRingBuffer`, `CudaGraphExecutor`, `AmdRdnaEngine` HSACO kernels, `MetalComputeEngine`, `XdnaNpuDriver`, `VulkanMegaArena`, and TDR troubleshooting.
- Review [Architecture](../architecture.md) for the 64-byte `GpuWorkTask` descriptor layout and driver isolation rules.
- Check [Benchmarks](../benchmarks.md) for measured CUDA Graph, HIP, Direct3D 12, DirectML, Vulkan, Apple M6 Metal 4, and AMD XDNA 2 results.
