// <copyright file="DeviceSync.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Gpu.Common;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.Versioning;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;
using Vortice.Direct3D12;

/// <summary>
/// Unified cross-backend GPU synchronization primitives across NVIDIA CUDA, AMD ROCm/HIP,
/// Vulkan, Direct3D 12, and Apple Metal.
/// </summary>
public static class DeviceSync
{
    /// <summary>
    /// Synchronizes all pending work on the specified <see cref="IGpuEngine"/>.
    /// </summary>
    public static void Synchronize(IGpuEngine engine)
    {
        ArgumentNullException.ThrowIfNull(engine);
        if (!engine.IsInitialized)
            throw new InvalidOperationException($"Engine '{engine.GetType().Name}' is not initialized.");

        engine.Synchronize();
    }

    /// <summary>
    /// Synchronizes all initialized, non-null engines in <paramref name="engines"/>.
    /// </summary>
    public static void SynchronizeAll(params ReadOnlySpan<IGpuEngine?> engines)
    {
        foreach (IGpuEngine? engine in engines)
        {
            if (engine is { IsInitialized: true })
            {
                engine.Synchronize();
            }
        }
    }

    /// <summary>
    /// Attempts to synchronize <paramref name="engine"/> without throwing on teardown or uninitialized states.
    /// </summary>
    public static bool TrySynchronize(IGpuEngine? engine, out Exception? error)
    {
        error = null;
        if (engine is null || !engine.IsInitialized)
            return false;

        try
        {
            engine.Synchronize();
            return true;
        }
        catch (Exception ex)
        {
            error = ex;
            return false;
        }
    }

    /// <summary>
    /// Synchronizes an NVIDIA CUDA stream or the current CUDA context (<paramref name="stream"/> == <see cref="IntPtr.Zero"/>).
    /// </summary>
    public static void SynchronizeCuda(IntPtr stream = default)
    {
        if (!CuDriver.IsAvailable())
            throw new PlatformNotSupportedException("NVIDIA CUDA driver is unavailable.");

        GpuBuffer<byte>.EnsureCudaContext();
        if (stream != IntPtr.Zero)
        {
            CuDriver.Check(CuDriver.StreamSynchronize(stream), "cuStreamSynchronize");
        }
        else
        {
            CuDriver.Check(CuDriver.CtxSynchronize(), "cuCtxSynchronize");
        }
    }

    /// <summary>
    /// Synchronizes an AMD HIP stream or device (<paramref name="stream"/> == <see cref="IntPtr.Zero"/>).
    /// Uses <c>hipDeviceSynchronize</c> instead of <c>hipCtxSynchronize</c> to avoid Windows <c>amdhip64*.dll</c> error 801.
    /// </summary>
    public static void SynchronizeHip(IntPtr stream = default, int deviceOrdinal = 0)
    {
        if (!HipDriver.IsAvailable())
            throw new PlatformNotSupportedException("AMD HIP driver is unavailable.");
        if (deviceOrdinal < 0)
            throw new ArgumentOutOfRangeException(nameof(deviceOrdinal), "Device ordinal must be non-negative.");

        HipDriver.Check(HipDriver.Init(0), "hipInit");
        HipDriver.Check(HipDriver.SetDevice(deviceOrdinal), "hipSetDevice");
        if (stream != IntPtr.Zero)
        {
            HipDriver.Check(HipDriver.StreamSynchronize(stream), "hipStreamSynchronize");
        }
        else
        {
            HipDriver.Check(HipDriver.DeviceSynchronize(), "hipDeviceSynchronize");
        }
    }

    /// <summary>
    /// Synchronizes the compute queue on a <see cref="VulkanContext"/>.
    /// </summary>
    public static void SynchronizeVulkan(VulkanContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        context.Synchronize();
    }

    /// <summary>
    /// Synchronizes the compute queue on an initialized <see cref="VulkanEngine"/>.
    /// </summary>
    public static void SynchronizeVulkan(VulkanEngine engine)
    {
        ArgumentNullException.ThrowIfNull(engine);
        engine.Synchronize();
    }

    /// <summary>
    /// Synchronizes the compute queue fence on a <see cref="D3D12ComputeEngine"/>.
    /// </summary>
    public static void SynchronizeD3D12(D3D12ComputeEngine engine)
    {
        ArgumentNullException.ThrowIfNull(engine);
        engine.Synchronize();
    }

    /// <summary>
    /// Synchronizes pending unwaited command buffers on a <see cref="MetalComputeEngine"/>.
    /// </summary>
    public static void SynchronizeMetal(MetalComputeEngine engine)
    {
        ArgumentNullException.ThrowIfNull(engine);
        engine.Synchronize();
    }

    /// <summary>
    /// Waits for all in-flight transfers or compute operations affecting <paramref name="buffer"/>.
    /// </summary>
    public static void WaitForBuffer<T>(GpuBuffer<T> buffer, IntPtr stream = default) where T : unmanaged
    {
        ArgumentNullException.ThrowIfNull(buffer);
        ObjectDisposedException.ThrowIf(buffer.IsDisposed, buffer);

        switch (buffer.BackendKind)
        {
            case GpuBackendKind.Cuda:
                SynchronizeCuda(stream);
                break;
            case GpuBackendKind.Hip:
                SynchronizeHip(stream, buffer.DeviceOrdinal);
                break;
            case GpuBackendKind.Vulkan:
                if (buffer.BackendState is GpuBuffer<T>.VulkanSliceBacking sliceBacking)
                {
                    sliceBacking.Context.Synchronize();
                }
                else if (buffer.BackendState is VulkanContext vkCtx)
                {
                    vkCtx.Synchronize();
                }
                else if (buffer.UnderlyingResource is VulkanDeviceBuffer vkBuf)
                {
                    vkBuf.Context.Synchronize();
                }
                break;
            case GpuBackendKind.D3D12:
                if (!OperatingSystem.IsWindows())
                    throw new PlatformNotSupportedException("Direct3D 12 synchronization is only supported on Windows.");
                WaitForBufferD3D12(buffer);
                break;
            case GpuBackendKind.Metal:
                if (buffer.BackendState is MetalComputeEngine metal && metal.IsInitialized)
                {
                    metal.Synchronize();
                }
                break;
            case GpuBackendKind.HostMapped:
            case GpuBackendKind.Unknown:
                break;
        }
    }

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void WaitForBufferD3D12<T>(GpuBuffer<T> buffer) where T : unmanaged
    {
        if (buffer.BackendState is ID3D12Device device)
        {
            D3D12TransferContext.GetOrCreate(device).Synchronize();
        }
    }
}
