// <copyright file="IMetalRuntime.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

using System;
using System.Runtime.InteropServices;

namespace Glacier.Gpu.Drivers;

/// <summary>
/// Metal 3D grid dimensions matching native <c>MTLSize</c> (<c>NSUInteger width, height, depth</c>).
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public readonly record struct MTLSize(nuint Width, nuint Height, nuint Depth)
{
    public static MTLSize Create1D(nuint width) => new(width, 1, 1);
    public static MTLSize Create2D(nuint width, nuint height) => new(width, height, 1);
}

/// <summary>
/// Metal buffer resource options matching <c>MTLResourceOptions</c> (<c>NSUInteger</c>).
/// </summary>
[Flags]
public enum MTLResourceOptions : ulong
{
    CpuCacheModeDefaultCache = 0UL,
    CpuCacheModeWriteCombined = 1UL << 0,
    StorageModeShared = 0UL << 4,
    StorageModeManaged = 1UL << 4,
    StorageModePrivate = 2UL << 4,
    StorageModeMemoryless = 3UL << 4,
    HazardTrackingModeDefault = 0UL
}

/// <summary>
/// Apple Metal GPU family enum values matching <c>MTLGPUFamily</c> (<c>NSInteger</c>) in <c>MTLDevice.h</c>.
/// </summary>
public enum MTLGPUFamily : long
{
    Unknown = 0,
    Apple1 = 1001,
    Apple2 = 1002,
    Apple3 = 1003,
    Apple4 = 1004,
    Apple5 = 1005,
    Apple6 = 1006,
    Apple7 = 1007,  // M1 / A14
    Apple8 = 1008,  // M2 / A15 / A16
    Apple9 = 1009,  // M3 / M4 / A17 Pro / A18
    Apple10 = 1010, // M5 / next-gen Apple Silicon
    Apple11 = 1011, // M6 (macOS 27.3 SDK verified)
    Mac2 = 2002,
    Common1 = 3001,
    Common2 = 3002,
    Common3 = 3003,
    Metal3 = 5001,
    Metal4 = 5002
}

/// <summary>
/// Resolved Apple Silicon GPU family metadata and capabilities.
/// </summary>
public sealed record AppleSiliconFamilyInfo(
    string Generation,
    string Architecture,
    MTLGPUFamily MetalGpuFamily,
    int EstimatedGpuCores,
    bool SupportsBfloat16,
    bool SupportsDynamicCaching,
    bool SupportsMeshShaders,
    bool SupportsRayTracing
);

/// <summary>
/// Hardware properties queried from an <c>id&lt;MTLDevice&gt;</c>.
/// </summary>
public sealed record MetalDeviceProperties(
    string Name,
    bool HasUnifiedMemory,
    bool IsLowPower,
    bool IsHeadless,
    ulong RecommendedMaxWorkingSetSize,
    nuint MaxThreadsPerThreadgroupWidth,
    MTLGPUFamily HighestSupportedFamily
);

/// <summary>
/// Abstraction over the Apple Metal Objective-C runtime for Native AOT execution on macOS/iOS
/// and deterministic mockable testing on Windows/Linux.
/// </summary>
public interface IMetalRuntime
{
    bool IsAvailable { get; }
    int GetDeviceCount();
    IntPtr CreateDevice(int deviceIndex = 0);
    void RetainObject(IntPtr handle);
    void ReleaseObject(IntPtr handle);

    MetalDeviceProperties GetDeviceProperties(IntPtr device);
    bool SupportsFamily(IntPtr device, MTLGPUFamily family);

    IntPtr CreateCommandQueue(IntPtr device);
    IntPtr CreateSharedBuffer(IntPtr device, nuint byteLength);
    IntPtr CreateSharedBufferWithBytes(IntPtr device, ReadOnlySpan<byte> data);
    IntPtr GetBufferContents(IntPtr buffer);
    nuint GetBufferLength(IntPtr buffer);

    IntPtr CompileLibrary(IntPtr device, string mslSource, out string? errorMessage);
    IntPtr GetFunction(IntPtr library, string functionName);
    IntPtr CreateComputePipelineState(IntPtr device, IntPtr function, out string? errorMessage);
    nuint GetMaxTotalThreadsPerThreadgroup(IntPtr pipelineState);
    nuint GetThreadExecutionWidth(IntPtr pipelineState);

    IntPtr CreateCommandBuffer(IntPtr commandQueue);
    IntPtr CreateComputeCommandEncoder(IntPtr commandBuffer);
    void SetComputePipelineState(IntPtr encoder, IntPtr pipelineState);
    void SetBuffer(IntPtr encoder, IntPtr buffer, nuint offset, nuint index);
    void SetBytes(IntPtr encoder, ReadOnlySpan<byte> data, nuint index);
    void DispatchThreadgroups(IntPtr encoder, MTLSize threadgroupsPerGrid, MTLSize threadsPerThreadgroup);
    void DispatchThreads(IntPtr encoder, MTLSize threadsPerGrid, MTLSize threadsPerThreadgroup);
    void EndEncoding(IntPtr encoder);
    void Commit(IntPtr commandBuffer);
    void WaitUntilCompleted(IntPtr commandBuffer);
}
