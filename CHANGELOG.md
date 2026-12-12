# Changelog

All notable changes to `Glacier.Gpu` are documented here.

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
