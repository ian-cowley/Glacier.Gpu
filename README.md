![Glacier.Gpu Banner](assets/banner.jpg)

# Glacier.Gpu

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![NuGet Version](https://img.shields.io/nuget/v/Glacier.Gpu.svg)](https://www.nuget.org/packages/Glacier.Gpu/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-06b6d4.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.Gpu` is a bare-metal GPU execution and device-memory library written in pure C# for `.NET 10+`.

It binds directly to installed OS graphics, compute, and NPU drivers—NVIDIA CUDA (`nvcuda.dll` / `libcuda.so.1`), Direct3D 12 Compute, DirectML NPU/GPU graphs, Vulkan 1.3, AMD HIP (`amdhip64*.dll` / `libamdhip64.so`), Apple Silicon Metal 4 (`MTLGPUFamilyApple11`), and AMD XDNA 2 NPUs (`XdnaNpuDriver` over XRT C APIs and Linux `/dev/accel/accel*` `amdxdna` ioctls)—so C# applications allocate unified `GpuBuffer<T>` VRAM or zero-copy UMA blocks, synchronize cleanly via `DeviceSync`, inspect/extract multi-arch Code Object V5 `.hsaco` bundles, replay CUDA Graphs, and dispatch persistent ring or Vulkan BDA compute kernels without bundling CUDA or C++ runtime installers.

![Glacier.Gpu Overview](assets/overview.jpg)

## Quick Start

```bash
dotnet add package Glacier.Gpu
```

```csharp
using Glacier.Gpu.Common;
using Glacier.Gpu.Engines;
using Glacier.Gpu.Factory;

// 1. Discover hardware and initialize the optimal engine
using IGpuEngine engine = GpuEngineFactory.CreateOptimalEngine();
Console.WriteLine($"{engine.DeviceInfo.DeviceName} ({engine.DeviceInfo.Architecture})");

// 2. Allocate and round-trip a unified GpuBuffer<T> across CUDA, HIP, Vulkan, D3D12, or Metal
using GpuBuffer<float> gpuBuf = GpuBuffer<float>.Allocate(engine, 1024);
using PinnedHostBuffer<float> hostBuf = PinnedHostBuffer<float>.AllocateOptimal(engine, 1024);
hostBuf.Span.Fill(1.0f);
gpuBuf.CopyFromHost(hostBuf.ReadOnlySpan);
DeviceSync.WaitForBuffer(gpuBuf);

// 3. Or allocate a host-mapped zero-copy buffer on Direct3D 12 (Windows)
using var d3d = GpuEngineFactory.TryCreateD3D12Engine();
if (d3d != null)
{
    using UnifiedMemoryBlock<float> block = d3d.AllocateZeroCopy<float>(1024);
    block.Span.Fill(1.0f);
    Console.WriteLine($"GPU VA: 0x{block.DevicePointer:X16}");
}
```

## Highlights

Measured in Release on Windows 11 (`RTX 4060 Laptop` + `Radeon 890M` + `Ryzen AI 9 HX 370 XDNA 2`), Fedora 45 Linux (`Radeon 890M` + `/dev/accel/accel0` `amdxdna`), and macOS 27.3 (`Apple M6`, Metal 4 `Apple11`, 32 GiB UMA):

| Backend / Benchmark | Hardware / Scope | Measured Result | Key Types |
| :--- | :--- | :--- | :--- |
| **Apple Silicon Metal 4 UMA** | Apple M6 (`Apple11`, 32 GiB UMA) | **133.8 GB/s** zero-copy `MTLStorageModeShared` (`192 MiB` `vector_add`, `1.51 ms`) | `MetalComputeEngine`, `MetalDevice` |
| **AMD XDNA 2 NPU (XRT & `amdxdna`)** | Ryzen AI 9 HX 370 (Win11 & Fedora 45) | Native XRT `2.21`/`2.28` BO & kernel bindings + Linux `DRM_IOCTL_AMDXDNA_GET_INFO` (`8x6` AIE2P tiles, `1.27/1.80 GHz`) | `XdnaNpuDriver`, `AmdXdnaGetParam` |
| **Unified `GpuBuffer<T>` (16 MB Transfers)** | RTX 4060 / Radeon 890M | **248.77 GB/s** CUDA DtoD; **39.06 / 14.61 GB/s** Vulkan HtoD/DtoH; **14.98 / 16.73 GB/s** HIP; **6.34 / 5.77 GB/s** D3D12 | `GpuBuffer<T>`, `DeviceSync`, `GpuBufferPool<T>` |
| **CUDA Graph 16-Kernel Replay** | RTX 4060 Laptop (`sm_89`) | **31.62 us/batch** vs `174.17 us` direct (`5.51x`, `40 B` alloc) | `CudaGraphExecutor`, `NvidiaSassEngine` |
| **Ring Buffer vs `cuLaunchKernel`** | RTX 4060 Laptop (`sm_89`) | **1.118 us** (`894.1K/s`) vs `10.495 us` (`9.4x` faster enqueue) | `PersistentRingBuffer`, `GpuWorkTask` |
| **AMD HIP HSACO Zero-Copy & FMA** | Radeon 890M (`gfx1150`) | **23.40 us** zero-copy, **105.96 us** GEMV (**77.43 GB/s**), **2.75 TFLOPS** FMA | `AmdRdnaEngine`, `HipDriver`, `HsacoBundle` |
| **Vulkan `VulkanMegaArena` & BDA** | RTX 4060 / Radeon 890M | **0.070 / 0.087 us** (`7,427x` / `5,794x` vs `vkAllocateMemory`), **0 B/op** BDA | `VulkanEngine`, `VulkanMegaArena`, `VulkanCommandBatch` |
| **Direct3D 12 & DirectML NPU** | Radeon 890M / CPU Host | **7.71 us** D3D12 dispatch; **679.0 ns** DirectML graph build | `D3D12ComputeEngine`, `DirectMlGraphDelegate` |
| **Dual-GPU Concurrent Overlap** | RTX 4060 + Radeon 890M | **114.87 ms** concurrent (`13.36 TFLOPS` NV + `39.65 GB/s` AMD DMA) | `HeterogeneousEngine` |

See [docs/benchmarks.md](docs/benchmarks.md) for complete adapter tables, staging transfer speeds, and `DispatchBenchmarks`.

## Go Deeper

- [Getting Started Tutorial](docs/tutorials/01_getting_started.md) — package install, adapter discovery, and zero-copy allocation
- [User Manual](docs/manual.md) — unified `GpuBuffer<T>`, `DeviceSync`, `HsacoBundle`, CUDA Graphs, `PersistentRingBuffer`, AMD HIP, D3D12, Vulkan compute, and TDR guidance
- [Architecture](docs/architecture.md) — driver isolation, `GpuBackendKind` transfer routing, 64-byte ring descriptors, `VulkanMegaArena`, and DirectML NPU routing
- [Benchmarks](docs/benchmarks.md) — physical hardware telemetry across CUDA, D3D12, HIP, Vulkan, Metal 4, and XDNA 2
- [Upgrade Plan](docs/V2_UPGRADE_PLAN.md) — `v2.0.0` architecture, backward-compatibility matrix, and verification summary
- [Demo Sample](samples/Glacier.Gpu.Demo/Program.cs) & [Changelog](CHANGELOG.md) — runnable sample and release notes (`v1.2.2`–`v2.1.0`)

## Part of the Glacier Ecosystem

`Glacier.Gpu` supplies the low-level driver and device-memory layer across the [Glacier Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem):

| Repository | Integration |
| :--- | :--- |
| **[Glacier.Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem)** | Catalog, Rosetta Stone, architecture blueprint, and multi-package tutorials across all Glacier repos |
| **[Glacier.Compute](https://github.com/ian-cowley/Glacier.Compute)** | Compiles SSA graphs into PTX, SPIR-V, MSL, and HIP C++ shaders via `GlacierComputeBridge` |
| **[Glacier.Tensor](https://github.com/ian-cowley/Glacier.Tensor)** | Uses CUDA, Direct3D 12, Vulkan, HIP, and Metal 4 backends for `DeviceResidentTensor<T>` GEMM |
| **[Glacier.Inference](https://github.com/ian-cowley/Glacier.Inference)** | Pure C# GGUF LLM runtime running over direct CUDA, Vulkan, Direct3D 12, AMD HIP, Metal 4, and XDNA 2 drivers |
| **[Glacier.Plot](https://github.com/ian-cowley/Glacier.Plot)** | GPU-accelerated 2D plotting engine rendering 10M+ points at 60–120 FPS |

## Credits & Support

Created by **Ian Cowley** — **[Glacier Software](https://glaciersoftware.dev/)** · MIT License ([LICENSE](LICENSE))

Developed by Ian Cowley, Antigravity (Google DeepMind), and Claude.

- **Website & Docs:** [glaciersoftware.dev](https://glaciersoftware.dev/)
- **All Repositories:** [github.com/ian-cowley](https://github.com/ian-cowley)
- **GitHub Sponsors:** [github.com/sponsors/ian-cowley](https://github.com/sponsors/ian-cowley)
- **Buy Me a Coffee:** [buymeacoffee.com/glaciersoftware](https://buymeacoffee.com/glaciersoftware)
