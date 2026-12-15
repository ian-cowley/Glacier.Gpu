// <copyright file="PinnedHostBuffer.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Gpu.Common;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;

/// <summary>
/// Page-locked or cacheline-aligned host staging buffer for zero-copy UMA access and high-throughput DMA transfers.
/// Supports CUDA (<c>cuMemHostAlloc</c>), AMD HIP (<c>hipHostMalloc</c>), and 64-byte aligned unmanaged host fallback
/// for Vulkan, Direct3D 12, Metal, and CPU execution.
/// </summary>
/// <typeparam name="T">Unmanaged element type.</typeparam>
public sealed unsafe class PinnedHostBuffer<T> : IDisposable where T : unmanaged
{
    private IntPtr _hostPointer;
    private IntPtr _devicePointer;
    private readonly int _elementCount;
    private readonly nuint _sizeInBytes;
    private readonly Action<IntPtr>? _freeAction;
    private int _disposed;

    /// <summary>Gets the pinned or aligned host memory pointer.</summary>
    public IntPtr HostPointer => _hostPointer;

    /// <summary>Gets the device-mapped pointer when <see cref="IsDeviceMapped"/> is true; otherwise <see cref="IntPtr.Zero"/>.</summary>
    public IntPtr DevicePointer => _devicePointer;

    /// <summary>Gets the allocated element count.</summary>
    public int ElementCount => _elementCount;

    /// <summary>Gets the allocated element count (alias for <see cref="ElementCount"/>).</summary>
    public int Length => _elementCount;

    /// <summary>Gets the allocated size in bytes.</summary>
    public nuint SizeInBytes => _sizeInBytes;

    /// <summary>Gets the backend kind that owns this allocation.</summary>
    public GpuBackendKind BackendKind { get; }

    /// <summary>Gets a value indicating whether the buffer is mapped into a GPU address space.</summary>
    public bool IsDeviceMapped => _devicePointer != IntPtr.Zero;

    /// <summary>Gets a value indicating whether the memory is page-locked directly by a GPU driver.</summary>
    public bool IsDriverPinned { get; }

    /// <summary>Gets a value indicating whether this buffer has been disposed.</summary>
    public bool IsDisposed => Volatile.Read(ref _disposed) != 0;

    /// <summary>Gets a writable <see cref="Span{T}"/> over the host buffer.</summary>
    public Span<T> Span
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            return _elementCount == 0
                ? Span<T>.Empty
                : new Span<T>((void*)_hostPointer, _elementCount);
        }
    }

    /// <summary>Gets a read-only <see cref="ReadOnlySpan{T}"/> over the host buffer.</summary>
    public ReadOnlySpan<T> ReadOnlySpan
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            return _elementCount == 0
                ? ReadOnlySpan<T>.Empty
                : new ReadOnlySpan<T>((void*)_hostPointer, _elementCount);
        }
    }

    private PinnedHostBuffer(
        IntPtr hostPointer,
        IntPtr devicePointer,
        int elementCount,
        GpuBackendKind backendKind,
        bool isDriverPinned,
        Action<IntPtr>? freeAction)
    {
        _hostPointer = hostPointer;
        _devicePointer = devicePointer;
        _elementCount = elementCount;
        _sizeInBytes = checked((nuint)((ulong)elementCount * (ulong)sizeof(T)));
        BackendKind = backendKind;
        IsDriverPinned = isDriverPinned;
        _freeAction = freeAction;
    }

    /// <summary>
    /// Allocates driver-pinned host memory on NVIDIA CUDA (<c>cuMemHostAlloc</c>).
    /// </summary>
    public static PinnedHostBuffer<T> AllocateCuda(int elementCount, bool deviceMapped = true)
    {
        if (elementCount < 0)
            throw new ArgumentOutOfRangeException(nameof(elementCount), "Element count must be non-negative.");
        if (!CuDriver.IsAvailable())
            throw new PlatformNotSupportedException("NVIDIA CUDA driver is unavailable.");

        GpuBuffer<T>.EnsureCudaContext();

        nuint bytes = (nuint)Math.Max(1UL, (ulong)elementCount * (ulong)sizeof(T));
        uint flags = CuDriver.CU_MEMHOSTALLOC_PORTABLE | (deviceMapped ? CuDriver.CU_MEMHOSTALLOC_DEVICEMAP : 0u);
        CuDriver.Check(CuDriver.MemHostAlloc(out IntPtr hostPtr, bytes, flags), "cuMemHostAlloc");

        IntPtr devPtr = IntPtr.Zero;
        if (deviceMapped)
        {
            try
            {
                CuDriver.Check(CuDriver.MemHostGetDevicePointer(out devPtr, hostPtr, 0), "cuMemHostGetDevicePointer");
            }
            catch
            {
                CuDriver.MemFreeHost(hostPtr);
                throw;
            }
        }

        return new PinnedHostBuffer<T>(
            hostPtr,
            devPtr,
            elementCount,
            GpuBackendKind.Cuda,
            isDriverPinned: true,
            p =>
            {
                if (CuDriver.IsAvailable())
                {
                    GpuBuffer<T>.EnsureCudaContext();
                    CuDriver.MemFreeHost(p);
                }
            });
    }

    /// <summary>
    /// Allocates driver-pinned host memory on AMD HIP (<c>hipHostMalloc</c>).
    /// </summary>
    public static PinnedHostBuffer<T> AllocateHip(int elementCount, bool deviceMapped = true, int deviceOrdinal = 0)
    {
        if (elementCount < 0)
            throw new ArgumentOutOfRangeException(nameof(elementCount), "Element count must be non-negative.");
        if (deviceOrdinal < 0)
            throw new ArgumentOutOfRangeException(nameof(deviceOrdinal), "Device ordinal must be non-negative.");
        if (!HipDriver.IsAvailable())
            throw new PlatformNotSupportedException("AMD HIP driver is unavailable.");

        HipDriver.Check(HipDriver.Init(0), "hipInit");
        HipDriver.Check(HipDriver.SetDevice(deviceOrdinal), "hipSetDevice");

        nuint bytes = (nuint)Math.Max(1UL, (ulong)elementCount * (ulong)sizeof(T));
        uint flags = HipDriver.HIP_HOST_MALLOC_PORTABLE | (deviceMapped ? HipDriver.HIP_HOST_MALLOC_MAPPED : 0u);
        HipDriver.Check(HipDriver.HostMalloc(out IntPtr hostPtr, bytes, flags), "hipHostMalloc");

        IntPtr devPtr = IntPtr.Zero;
        if (deviceMapped)
        {
            try
            {
                HipDriver.Check(HipDriver.HostGetDevicePointer(out devPtr, hostPtr, 0), "hipHostGetDevicePointer");
            }
            catch
            {
                HipDriver.HostFree(hostPtr);
                throw;
            }
        }

        return new PinnedHostBuffer<T>(
            hostPtr,
            devPtr,
            elementCount,
            GpuBackendKind.Hip,
            isDriverPinned: true,
            p =>
            {
                if (HipDriver.IsAvailable())
                {
                    HipDriver.SetDevice(deviceOrdinal);
                    HipDriver.HostFree(p);
                }
            });
    }

    /// <summary>
    /// Allocates 64-byte cacheline-aligned unmanaged host staging memory.
    /// </summary>
    public static PinnedHostBuffer<T> AllocateHost(int elementCount, GpuBackendKind backendHint = GpuBackendKind.HostMapped)
    {
        if (elementCount < 0)
            throw new ArgumentOutOfRangeException(nameof(elementCount), "Element count must be non-negative.");

        nuint bytes = (nuint)Math.Max(64UL, (ulong)elementCount * (ulong)sizeof(T));
        void* pMem = NativeMemory.AlignedAlloc(bytes, 64);
        NativeMemory.Clear(pMem, bytes);

        return new PinnedHostBuffer<T>(
            (IntPtr)pMem,
            IntPtr.Zero,
            elementCount,
            backendHint,
            isDriverPinned: false,
            p => NativeMemory.AlignedFree((void*)p));
    }

    /// <summary>
    /// Allocates the optimal pinned/aligned host staging buffer for the specified <see cref="IGpuEngine"/>.
    /// Uses driver-pinned mapped memory for CUDA and HIP, and 64-byte aligned staging for Vulkan, D3D12, Metal, and DirectML.
    /// </summary>
    public static PinnedHostBuffer<T> AllocateOptimal(IGpuEngine engine, int elementCount)
    {
        ArgumentNullException.ThrowIfNull(engine);
        if (elementCount < 0)
            throw new ArgumentOutOfRangeException(nameof(elementCount), "Element count must be non-negative.");

        return engine switch
        {
            NvidiaSassEngine => AllocateCuda(elementCount, deviceMapped: true),
            AmdRdnaEngine amd => AllocateHip(elementCount, deviceMapped: true, deviceOrdinal: amd.DeviceOrdinal),
            HeterogeneousEngine => AllocateCuda(elementCount, deviceMapped: true),
            VulkanEngine => AllocateHost(elementCount, GpuBackendKind.Vulkan),
            D3D12ComputeEngine => AllocateHost(elementCount, GpuBackendKind.D3D12),
            MetalComputeEngine => AllocateHost(elementCount, GpuBackendKind.Metal),
            _ => AllocateHost(elementCount, GpuBackendKind.HostMapped)
        };
    }

    /// <summary>Copies data from a source span into this host buffer.</summary>
    public void CopyFrom(ReadOnlySpan<T> source, int dstElementOffset = 0)
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        if ((uint)dstElementOffset > (uint)_elementCount || source.Length > _elementCount - dstElementOffset)
            throw new ArgumentOutOfRangeException(nameof(dstElementOffset), "Source span exceeds buffer capacity at the specified offset.");

        if (!source.IsEmpty)
        {
            source.CopyTo(Span.Slice(dstElementOffset, source.Length));
        }
    }

    /// <summary>Copies data from this host buffer into a destination span.</summary>
    public void CopyTo(Span<T> destination, int srcElementOffset = 0)
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        if ((uint)srcElementOffset > (uint)_elementCount || destination.Length > _elementCount - srcElementOffset)
            throw new ArgumentOutOfRangeException(nameof(srcElementOffset), "Destination span exceeds buffer bounds at the specified offset.");

        if (!destination.IsEmpty)
        {
            ReadOnlySpan.Slice(srcElementOffset, destination.Length).CopyTo(destination);
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            IntPtr ptr = _hostPointer;
            _hostPointer = IntPtr.Zero;
            _devicePointer = IntPtr.Zero;
            if (ptr != IntPtr.Zero)
            {
                _freeAction?.Invoke(ptr);
            }
        }
    }
}
