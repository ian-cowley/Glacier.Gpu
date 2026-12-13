![Glacier.Gpu Banner](assets/banner.jpg)

# Glacier.Gpu

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![NuGet Version](https://img.shields.io/nuget/v/Glacier.Gpu.svg)](https://www.nuget.org/packages/Glacier.Gpu/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)

`Glacier.Gpu` is a bare-metal GPU execution and device-memory library written in pure C# for .NET 10+.

It talks directly to installed OS graphics and compute drivers—NVIDIA CUDA (`nvcuda.dll` / `libcuda.so.1`), Apple Silicon Metal (`/System/Library/Frameworks/Metal.framework/Metal`), Direct3D 12 Compute, DirectML NPU/GPU graphs, Vulkan 1.3, and AMD HIP (`amdhip64.dll`)—so C# applications can allocate GPU or zero-copy UMA memory, dispatch custom compute kernels, replay CUDA Graphs, and coordinate dual-GPU workloads without requiring a CUDA Toolkit or C++ runtime install.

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
| **Apple Silicon Metal (`osx-arm64`, experimental — not yet run on Apple hardware)** | Pure C# `LibraryImport` ObjC trampolines, `MTLStorageModeShared` UMA zero-copy buffers, runtime MSL compilation, M1–M6 & A18 detection, and mockable `IMetalRuntime` harness | `MetalDriver`, `IMetalRuntime`, `MetalComputeEngine`, `MetalKernelSources` |
| **Direct3D 12 Compute & DirectML NPU** | HLSL/DXBC compute dispatch plus `DirectMlGraphDelegate` (`GEMM`, `Convolution`, `ElementWiseAdd`, `ReLU`, `GELU`, NPU/GPU selection, safe fallback) | `D3D12ComputeEngine`, `DirectMlEngine`, `DirectMlGraphDelegate`, `DirectMlGraphBuilder` |
| **Vulkan 1.3 Compute & BDA** | SPIR-V pipeline creation (`VkPipelineCache`), `VulkanMegaArena` 2 MiB slab sub-allocator, `VK_KHR_buffer_device_address` zero-descriptor push-constant dispatch (with descriptor-set fallback), `VulkanCommandBatch`, Wave32 / `CoopMatrix` (`VK_KHR_cooperative_matrix` F16/I8) / `dp4a` probing, 32 MB persistent staging | `VulkanEngine`, `VulkanContext`, `VulkanMegaArena`, `VulkanBufferSlice`, `VulkanCommandBatch`, `VulkanDeviceBuffer`, `VulkanComputePipeline` |
| **AMD HIP & Dual-GPU Overlap** | Native `amdhip64*.dll` / `libamdhip64.so` bindings, HSACO kernel dispatch, Wave32/Wave64 + CDNA/RDNA4 detection, zero-copy `hipHostMalloc`, and dual-GPU overlap | `AmdRdnaEngine`, `HipDriver`, `HeterogeneousEngine`, `UnifiedMemoryBlock<T>`, `GpuBuffer<T>` |
| **Compilation & `Glacier.Compute` Bridge** | PTX normalization, kernel caching, and in-memory PTX/SPIR-V/DXBC builders | `KernelCompiler`, `KernelCache`, `KernelSources`, `GlacierComputeBridge` |

## Platform & Compatibility

- Targets `.NET 10` (`<IsAotCompatible>true</IsAotCompatible>`, `<TreatWarningsAsErrors>true</TreatWarningsAsErrors>`).
- Windows supports Direct3D 12, DirectML (`DirectMlGraphDelegate` NPU/GPU + software fallback), NVIDIA CUDA (`nvcuda.dll`), AMD HIP (`amdhip64_7.dll` / `amdhip64_6.dll` / `amdhip64.dll`), and Vulkan (`vulkan-1.dll`). Linux supports NVIDIA CUDA (`libcuda.so.1`), AMD HIP (`libamdhip64.so`), and Vulkan (`libvulkan.so.1`). macOS (`osx-arm64`) and iOS target Apple Silicon Metal (`MetalComputeEngine`, **experimental — not yet run on Apple hardware**).
- Validate on a Mac: run `dotnet test Glacier.Gpu.slnx -c Release` on `osx-arm64`, compile built-in MSL kernels with `xcrun -sdk macosx metal`, and replace mock benchmarks with Apple M6 hardware numbers.
- `AmdRdnaEngine` executes embedded 7-architecture Code Object V5 HSACO kernels (`zero_copy_verify`, `vector_add`, `vector_fma_benchmark`, `wave_gemv_f32`). It also loads user HSACO modules on Wave32 RDNA (`gfx1100`–`gfx1201`) and Wave64 CDNA (`gfx90a`–`gfx950`) devices.
- `D3D12ComputeEngine` submits WDDM command lists (`GetOrCreateRingBuffer` throws `NotSupportedException`).

## Benchmarks

Measured with `dotnet run --project benchmarks/Glacier.Gpu.Benchmarks/Glacier.Gpu.Benchmarks.csproj -c Release` on Windows 11 (`.NET 10.0.16`, AMD Ryzen AI 9 HX 370 + RTX 4060 Laptop GPU + Radeon 890M):

| Benchmark | Hardware | Measured Result |
| :--- | :--- | :--- |
| **CUDA Graph 16-Kernel Replay** | RTX 4060 Laptop (`sm_89`) | **30.05 us/batch** vs `160.40 us` direct (`5.34x` faster, `40 B` alloc) |
| **SASS FP32 FMA Kernel** | RTX 4060 Laptop (`sm_89`) | **13.62 TFLOPS** (`1.23 ms`) |
| **Ring Buffer Enqueue vs `cuLaunchKernel`** | RTX 4060 Laptop (`sm_89`) | **1.628 us** (`614.1K/s`) vs `11.223 us` (`6.9x` faster enqueue) |
| **D3D12 Wave32 vs Wave64 GEMV (`1000x2048`)** | AMD Radeon 890M | **94.9 us** Wave32 vs `102.3 us` Wave64 (`+7.3%`, `1.08x`) |
| **AMD HIP HSACO Zero-Copy / Wave32 GEMV / FMA** | AMD Radeon 890M (`gfx1150`) | **71.70 us** zero-copy (`verified=True`), **123.66 us** GEMV (`66.34 GB/s`), **2.47 TFLOPS** FMA |
| **D3D12 Command-List Round-Trip** | AMD Radeon 890M | **14.46 us** dispatch / **88.49 us** round-trip |
| **Vulkan `DEVICE_LOCAL` Persistent Staging (`36 MB`)** | RTX 4060 / Radeon 890M | Upload **8.18 / 14.52 GB/s** \| Download **8.17 / 14.80 GB/s** (`HOST_CACHED`) |
| **Vulkan `VulkanMegaArena` (2 MiB slab, 500x 16 KB)** | RTX 4060 / Radeon 890M | **0.070 us** (`9,331x`) / **0.088 us** (`6,797x`) vs `vkAllocateMemory` (`653.14 / 600.81 us`) |
| **Vulkan BDA Zero-Desc & 16x `VulkanCommandBatch`** | RTX 4060 / Radeon 890M | **0 B/op**: **82.85 / 88.78 us** single, **9.64 / 7.15 us/k** batched (`8.62x / 12.28x`) |
| **Heterogeneous Concurrent Execution** | RTX 4060 + Radeon 890M | **112.74 ms** total (`13.32 TFLOPS` + `35.51 GB/s`) |
| **DirectML Graph Build+Compile (`ShortRun`)** | CPU Host (`GEMM + Add + ReLU`) | **679.0 ns** (`2,352 B` alloc) |
| **DirectML Graph Fallback (`64x128x64`)** | CPU Fallback (`GEMM + Add + ReLU`) | **435.202 us** (`50,128 B` alloc) |
| **Metal `DispatchVectorAdd` / `DispatchGemm`** | `mock runtime — measures managed dispatch overhead only, not GPU performance` (`4096` / `32x32`) | **258.1 ns** / **852.9 ns** (`80 B` alloc) |

See [docs/benchmarks.md](docs/benchmarks.md) for all adapter metrics and `DispatchBenchmarks`.

## Documentation

- [User Manual](docs/manual.md) — hardware discovery, CUDA Graphs, PersistentRingBuffer, AMD HIP HSACO dispatch, D3D12 HLSL/DXBC, Vulkan compute, PTX compilation, and TDR troubleshooting
- [Architecture](docs/architecture.md) — driver bindings, 64-byte ring descriptors, Vyukov turn-lease synchronization, AMD HIP Wave32/Wave64 HSACO architecture, heap staging heuristics, and constraints
- [Benchmarks](docs/benchmarks.md) — full physical hardware telemetry across CUDA, D3D12, HIP, and Vulkan
- [Changelog](CHANGELOG.md) — release history (`v1.2.2` – `v1.5.0`)

## License & Credits

Licensed under the [MIT License](LICENSE). Copyright (c) 2026 Ian Cowley.

Developed by Ian Cowley, Antigravity (Google DeepMind) and Claude.
