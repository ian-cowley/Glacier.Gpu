// <copyright file="GpuBackendKind.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Gpu.Common;

/// <summary>
/// Identifies the native GPU driver/API backend owning a <see cref="GpuBuffer{T}"/> or host staging allocation.
/// Disambiguates multi-API devices (such as NVIDIA CUDA vs. Vulkan, or AMD HIP vs. Vulkan vs. Direct3D 12).
/// </summary>
public enum GpuBackendKind
{
    /// <summary>Unknown or caller-managed custom allocation.</summary>
    Unknown = 0,

    /// <summary>NVIDIA CUDA Driver API (<c>nvcuda.dll</c> / <c>libcuda.so.1</c>).</summary>
    Cuda = 1,

    /// <summary>AMD ROCm / HIP Driver API (<c>amdhip64*.dll</c> / <c>libamdhip64.so</c>).</summary>
    Hip = 2,

    /// <summary>Vulkan Compute API (<c>vulkan-1.dll</c> / <c>libvulkan.so.1</c>).</summary>
    Vulkan = 3,

    /// <summary>Windows Direct3D 12 Compute (<c>d3d12.dll</c>).</summary>
    D3D12 = 4,

    /// <summary>Apple Metal Compute (<c>Metal.framework</c>).</summary>
    Metal = 5,

    /// <summary>Host-mapped / CPU-accessible unified or pinned memory.</summary>
    HostMapped = 6,

    /// <summary>AMD XDNA / XDNA 2 NPU via Xilinx Runtime (<c>xrt_coreutil.dll</c> / <c>libxrt_coreutil.so.2</c>) or Linux <c>amdxdna</c> accel DRM.</summary>
    XdnaNpu = 7
}
