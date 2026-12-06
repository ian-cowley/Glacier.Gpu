# Changelog

All notable changes to `Glacier.Gpu` are documented here.

## v1.3.0

- Fixed `VkPhysicalDeviceLimits` ABI (`uint` sizing `504B`/`824B`) and added Wave32/Subgroup, `VK_KHR_buffer_device_address` (BDA), and `VK_KHR_cooperative_matrix` capability probing (`F16`/`I8`).
- Added `VkPipelineCache`, `VulkanMegaArena` (2 MiB aligned slab sub-allocator), `DispatchComputeBda` zero-descriptor push-constant compute dispatch (with clean non-BDA descriptor-set fallback), and `VulkanCommandBatch`.
- Delivered `6,514x–7,893x` faster small-buffer allocation/free and `11.22x–25.65x` faster batched compute dispatch on Radeon 890M and RTX 4060.

## v1.2.2

- Aligned `Glacier.Compute` `1.1.2`, optimized CUDA/Vulkan dispatch paths, and streamlined CI.
