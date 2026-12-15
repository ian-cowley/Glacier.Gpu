// <copyright file="GpuMemoryCapabilities.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Gpu.Common;

using System;
using Glacier.Gpu.Engines;

/// <summary>
/// Topology and memory transfer capabilities queried from an active <see cref="IGpuEngine"/>.
/// Used by Wave 2 tensor and vector engines to select zero-copy UMA vs. staged VRAM allocation paths.
/// </summary>
public readonly record struct GpuMemoryCapabilities(
    GpuBackendKind BackendKind,
    GpuDeviceType DeviceType,
    bool IsUnifiedMemory,
    bool PreferDeviceLocalStaging,
    bool SupportsBufferDeviceAddress,
    bool SupportsAsyncCopy,
    bool SupportsPersistentRingBuffer,
    bool SupportsIntegerDotProduct,
    int WarpSize,
    ulong TotalMemoryBytes,
    ulong MaxStorageBufferRange,
    ulong RecommendedStagingChunkBytes)
{
    /// <summary>
    /// Queries memory and staging capabilities from an initialized <see cref="IGpuEngine"/>.
    /// </summary>
    public static GpuMemoryCapabilities FromEngine(IGpuEngine engine)
    {
        ArgumentNullException.ThrowIfNull(engine);
        if (!engine.IsInitialized)
            throw new InvalidOperationException($"Engine '{engine.GetType().Name}' must be initialized before querying memory capabilities.");

        GpuDeviceInfo info = engine.DeviceInfo;
        ulong totalMem = info.TotalMemoryBytes > 0 ? (ulong)info.TotalMemoryBytes : 0UL;

        return engine switch
        {
            NvidiaSassEngine => new GpuMemoryCapabilities(
                BackendKind: GpuBackendKind.Cuda,
                DeviceType: info.DeviceType,
                IsUnifiedMemory: info.IsUnifiedMemory,
                PreferDeviceLocalStaging: info.PreferDeviceLocalStaging,
                SupportsBufferDeviceAddress: true,
                SupportsAsyncCopy: true,
                SupportsPersistentRingBuffer: info.SupportsPersistentRingBuffer,
                SupportsIntegerDotProduct: info.SupportsIntegerDotProduct,
                WarpSize: info.WarpSize,
                TotalMemoryBytes: totalMem,
                MaxStorageBufferRange: totalMem,
                RecommendedStagingChunkBytes: 32UL * 1024UL * 1024UL),

            AmdRdnaEngine => new GpuMemoryCapabilities(
                BackendKind: GpuBackendKind.Hip,
                DeviceType: info.DeviceType,
                IsUnifiedMemory: info.IsUnifiedMemory,
                PreferDeviceLocalStaging: info.PreferDeviceLocalStaging,
                SupportsBufferDeviceAddress: true,
                SupportsAsyncCopy: true,
                SupportsPersistentRingBuffer: info.SupportsPersistentRingBuffer,
                SupportsIntegerDotProduct: info.SupportsIntegerDotProduct,
                WarpSize: info.WarpSize,
                TotalMemoryBytes: totalMem,
                MaxStorageBufferRange: totalMem,
                RecommendedStagingChunkBytes: info.IsUnifiedMemory ? 0UL : 32UL * 1024UL * 1024UL),

            VulkanEngine vk => new GpuMemoryCapabilities(
                BackendKind: GpuBackendKind.Vulkan,
                DeviceType: info.DeviceType,
                IsUnifiedMemory: info.IsUnifiedMemory,
                PreferDeviceLocalStaging: vk.PreferDeviceLocalStaging,
                SupportsBufferDeviceAddress: vk.SupportsBufferDeviceAddress,
                SupportsAsyncCopy: false,
                SupportsPersistentRingBuffer: info.SupportsPersistentRingBuffer,
                SupportsIntegerDotProduct: vk.SupportsIntegerDotProduct,
                WarpSize: (int)vk.SubgroupSize,
                TotalMemoryBytes: totalMem,
                MaxStorageBufferRange: vk.MaxStorageBufferRange,
                RecommendedStagingChunkBytes: vk.PreferDeviceLocalStaging ? VulkanContext.DefaultMaxStagingBytes : 0UL),

            D3D12ComputeEngine => new GpuMemoryCapabilities(
                BackendKind: GpuBackendKind.D3D12,
                DeviceType: info.DeviceType,
                IsUnifiedMemory: info.IsUnifiedMemory,
                PreferDeviceLocalStaging: !info.IsUnifiedMemory,
                SupportsBufferDeviceAddress: true,
                SupportsAsyncCopy: false,
                SupportsPersistentRingBuffer: false,
                SupportsIntegerDotProduct: info.SupportsIntegerDotProduct,
                WarpSize: info.WarpSize,
                TotalMemoryBytes: totalMem,
                MaxStorageBufferRange: totalMem,
                RecommendedStagingChunkBytes: 32UL * 1024UL * 1024UL),

            MetalComputeEngine => new GpuMemoryCapabilities(
                BackendKind: GpuBackendKind.Metal,
                DeviceType: info.DeviceType,
                IsUnifiedMemory: info.IsUnifiedMemory,
                PreferDeviceLocalStaging: info.PreferDeviceLocalStaging,
                SupportsBufferDeviceAddress: false,
                SupportsAsyncCopy: false,
                SupportsPersistentRingBuffer: false,
                SupportsIntegerDotProduct: info.SupportsIntegerDotProduct,
                WarpSize: info.WarpSize,
                TotalMemoryBytes: totalMem,
                MaxStorageBufferRange: totalMem,
                RecommendedStagingChunkBytes: 0UL),

            HeterogeneousEngine het => FromEngine(het.Nvidia),

            _ => new GpuMemoryCapabilities(
                BackendKind: GpuBackendKind.Unknown,
                DeviceType: info.DeviceType,
                IsUnifiedMemory: info.IsUnifiedMemory,
                PreferDeviceLocalStaging: info.PreferDeviceLocalStaging,
                SupportsBufferDeviceAddress: false,
                SupportsAsyncCopy: false,
                SupportsPersistentRingBuffer: info.SupportsPersistentRingBuffer,
                SupportsIntegerDotProduct: info.SupportsIntegerDotProduct,
                WarpSize: info.WarpSize,
                TotalMemoryBytes: totalMem,
                MaxStorageBufferRange: totalMem,
                RecommendedStagingChunkBytes: 16UL * 1024UL * 1024UL)
        };
    }
}
