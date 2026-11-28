![Glacier.Gpu Banner](assets/banner.jpg)

# Glacier.Gpu

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![.NET 10](https://img.shields.io/badge/.NET-10.0-purple.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![NuGet Version](https://img.shields.io/nuget/v/Glacier.Gpu.svg)](https://www.nuget.org/packages/Glacier.Gpu/)

`Glacier.Gpu` is a bare-metal GPU execution and device-memory library written in pure C# for .NET 10.

It talks directly to installed OS graphics and compute drivers—NVIDIA CUDA (`nvcuda.dll` / `libcuda.so.1`), Direct3D 12 Compute, DirectML, Vulkan 1.3, and AMD HIP (`amdhip64.dll`)—so C# applications can allocate GPU or zero-copy APU memory, dispatch custom compute kernels, replay CUDA Graphs, and coordinate dual-GPU workloads without requiring a CUDA Toolkit or C++ runtime install.

## Install

```bash
dotnet add package Glacier.Gpu
```

## Quick Start

```csharp
using Glacier.Gpu.Common;
using Glacier.Gpu.Engines;
using Glacier.Gpu.Factory;

// 1. Discover hardware and initialize the optimal engine
using IGpuEngine engine = GpuEngineFactory.CreateOptimalEngine();
Console.WriteLine($"{engine.DeviceInfo.DeviceName} ({engine.DeviceInfo.Architecture})");

// 2. Allocate a host-mapped zero-copy buffer on Direct3D 12 or AMD HIP
using var d3d = GpuEngineFactory.TryCreateD3D12Engine();
if (d3d != null)
{
    using UnifiedMemoryBlock<float> block = d3d.AllocateZeroCopy<float>(1024);
    block.Span.Fill(1.0f);
    Console.WriteLine($"GPU VA: 0x{block.DevicePointer:X16}");
}
```

## What You Can Do

| Backend / Subsystem | Capabilities | Key Types |
| :--- | :--- | :--- |
| **Hardware Discovery** | Probes NVIDIA CUDA, AMD HIP, Direct3D 12, DirectML, and Vulkan adapters | `GpuEngineFactory`, `IGpuEngine`, `GpuDeviceInfo`, `DirectMlDriver` |
| **NVIDIA CUDA & Graphs** | PTX/SASS loading (`ptxas.exe` or driver JIT), persistent ring buffer, multi-stream CUDA Graph capture | `NvidiaSassEngine`, `PersistentRingBuffer`, `GpuWorkTask`, `CudaGraphExecutor` |
| **Direct3D 12 Compute & DirectML** | HLSL and precompiled DXBC compute dispatch, device buffers, zero-copy upload heaps, DirectML probe | `D3D12ComputeEngine`, `DirectMlEngine` |
| **Vulkan 1.3 Compute** | SPIR-V pipeline creation, `dp4a` detection, topology-aware 32 MB staging to `DEVICE_LOCAL` VRAM | `VulkanEngine`, `VulkanContext`, `VulkanDeviceBuffer`, `VulkanComputePipeline` |
| **AMD HIP & Dual-GPU Overlap** | Host-mapped `hipHostMalloc` DMA buffers and concurrent NVIDIA + AMD execution | `AmdRdnaEngine`, `HeterogeneousEngine`, `UnifiedMemoryBlock<T>`, `GpuBuffer<T>` |
| **Compilation & `Glacier.Compute` Bridge** | PTX normalization, kernel caching, and in-memory PTX/SPIR-V/DXBC builders | `KernelCompiler`, `KernelCache`, `KernelSources`, `GlacierComputeBridge` |

## Platform & Compatibility

- Targets `.NET 10` (`<IsAotCompatible>true</IsAotCompatible>`, `<TreatWarningsAsErrors>true</TreatWarningsAsErrors>`).
- Windows supports Direct3D 12, DirectML, NVIDIA CUDA (`nvcuda.dll`), AMD HIP (`amdhip64.dll`), and Vulkan (`vulkan-1.dll`). Linux supports NVIDIA CUDA (`libcuda.so.1`) and Vulkan (`libvulkan.so.1`).
- `AmdRdnaEngine` handles HIP zero-copy host-mapped buffers and `hipMemcpy` DMA diagnostics; use `D3D12ComputeEngine` or `VulkanEngine` to execute compute shaders on AMD Radeon devices.
- `D3D12ComputeEngine` submits WDDM command lists (`GetOrCreateRingBuffer` throws `NotSupportedException`).

## Benchmarks

Measured with `dotnet run --project benchmarks/Glacier.Gpu.Benchmarks/Glacier.Gpu.Benchmarks.csproj -c Release` on Windows 11 (`.NET 10.0.15`, AMD Ryzen AI 9 HX 370 + RTX 4060 Laptop GPU + Radeon 890M):

| Benchmark | Hardware | Measured Result |
| :--- | :--- | :--- |
| **CUDA Graph 16-Kernel Replay** | RTX 4060 Laptop (`sm_89`) | **28.75 us/batch** vs `162.30 us` direct (`5.64x` faster) |
| **SASS FP32 FMA Kernel** | RTX 4060 Laptop (`sm_89`) | **13.72 TFLOPS** (`1.22 ms`) |
| **Ring Buffer Enqueue vs `cuLaunchKernel`** | RTX 4060 Laptop (`sm_89`) | **1.336 us** (`748.6K/s`) vs `10.442 us` (`7.8x` faster enqueue) |
| **D3D12 Wave32 vs Wave64 GEMV (`1000x2048`)** | AMD Radeon 890M | **84.1 us** Wave32 vs `92.0 us` Wave64 (`+8.6%`) |
| **D3D12 Command-List Round-Trip** | AMD Radeon 890M | **10.65 us** dispatch / **84.70 us** round-trip |
| **Vulkan `DEVICE_LOCAL` Staging Upload (`36 MB`)** | RTX 4060 / Radeon 890M | **6.29 GB/s** (`5.59 ms`) / **12.46 GB/s** (`2.82 ms`) |
| **Heterogeneous Concurrent Execution** | RTX 4060 + Radeon 890M | **126.81 ms** total (`13.34 TFLOPS` + `37.20 GB/s`) |

See [docs/benchmarks.md](docs/benchmarks.md) for all adapter metrics and `DispatchBenchmarks`.

## Documentation

- [User Manual](docs/manual.md) — hardware discovery, CUDA Graphs, PersistentRingBuffer, D3D12 HLSL/DXBC, Vulkan compute, PTX compilation, and TDR troubleshooting
- [Architecture](docs/architecture.md) — driver bindings, 64-byte ring descriptors, Vyukov turn-lease synchronization, heap staging heuristics, and constraints
- [Benchmarks](docs/benchmarks.md) — full physical hardware telemetry across CUDA, D3D12, HIP, and Vulkan

## License & Credits

Licensed under the [MIT License](LICENSE). Copyright (c) 2026 Ian Cowley.

Developed by Ian Cowley, Antigravity (Google DeepMind) and Claude.
