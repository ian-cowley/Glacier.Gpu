// <copyright file="GpuBuffer.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Gpu.Common;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.Versioning;
using System.Threading;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;
using Vortice.Direct3D12;

/// <summary>
/// Contiguous unmanaged GPU device memory buffer (VRAM) allocated directly on hardware.
/// Eliminates host memory duplication and provides unified host/device transfers across
/// NVIDIA CUDA, AMD ROCm/HIP, Vulkan, Direct3D 12, and Apple Metal.
/// </summary>
/// <typeparam name="T">Unmanaged element type (float, half, int, etc.).</typeparam>
public sealed unsafe class GpuBuffer<T> : IDisposable where T : unmanaged
{
    internal sealed class VulkanSliceBacking
    {
        public VulkanContext Context { get; }
        public VulkanBufferSlice Slice { get; }

        public VulkanSliceBacking(VulkanContext context, VulkanBufferSlice slice)
        {
            Context = context;
            Slice = slice;
        }
    }

    private IntPtr _devicePointer;
    private ulong _gpuVirtualAddress;
    private readonly int _elementCount;
    private readonly nuint _sizeInBytes;
    private readonly GpuDeviceType _deviceType;
    private readonly GpuBackendKind _backendKind;
    private readonly int _deviceOrdinal;
    private readonly IntPtr _hipContext;
    private readonly Action<IntPtr>? _freeAction;
    private readonly IDisposable? _underlyingResource;
    private object? _backendState;
    private int _disposed;

    /// <summary>Gets the raw device pointer (CUdeviceptr for CUDA, hipDeviceptr for HIP, VkBuffer handle for Vulkan, shared pointer for Metal).</summary>
    public IntPtr DevicePointer => _devicePointer;

    /// <summary>Gets the 64-bit GPU Virtual Address (Direct3D 12 / CUDA / HIP / Vulkan BDA).</summary>
    public ulong GpuVirtualAddress => _gpuVirtualAddress;

    /// <summary>Gets the total element count allocated.</summary>
    public int ElementCount => _elementCount;

    /// <summary>Gets the total buffer size in bytes.</summary>
    public nuint SizeInBytes => _sizeInBytes;

    /// <summary>Gets the hardware device type.</summary>
    public GpuDeviceType DeviceType => _deviceType;

    /// <summary>Gets the native GPU API backend owning this buffer.</summary>
    public GpuBackendKind BackendKind => _backendKind;

    /// <summary>Gets the ordinal of the device owning this buffer.</summary>
    public int DeviceOrdinal => _deviceOrdinal;

    /// <summary>Gets the underlying native resource object, if applicable.</summary>
    public object? UnderlyingResource => _underlyingResource;

    internal object? BackendState => _backendState;

    /// <summary>Gets a value indicating whether this buffer has been disposed.</summary>
    public bool IsDisposed => Volatile.Read(ref _disposed) != 0;

    /// <summary>
    /// Initializes a new instance of the <see cref="GpuBuffer{T}"/> class.
    /// </summary>
    public GpuBuffer(
        IntPtr devicePointer,
        ulong gpuVirtualAddress,
        int elementCount,
        GpuDeviceType deviceType,
        Action<IntPtr>? freeAction = null,
        IDisposable? underlyingResource = null)
        : this(
            devicePointer,
            gpuVirtualAddress,
            elementCount,
            deviceType,
            InferBackendKind(deviceType, underlyingResource),
            deviceOrdinal: 0,
            hipContext: IntPtr.Zero,
            freeAction,
            underlyingResource,
            backendState: null)
    {
    }

    internal GpuBuffer(
        IntPtr devicePointer,
        ulong gpuVirtualAddress,
        int elementCount,
        GpuDeviceType deviceType,
        GpuBackendKind backendKind,
        int deviceOrdinal = 0,
        IntPtr hipContext = default,
        Action<IntPtr>? freeAction = null,
        IDisposable? underlyingResource = null,
        object? backendState = null)
    {
        if (elementCount < 0)
            throw new ArgumentOutOfRangeException(nameof(elementCount), "Element count must be non-negative.");

        _devicePointer = devicePointer;
        _gpuVirtualAddress = gpuVirtualAddress;
        _elementCount = elementCount;
        _sizeInBytes = checked((nuint)((ulong)elementCount * (ulong)sizeof(T)));
        _deviceType = deviceType;
        _backendKind = backendKind;
        _deviceOrdinal = deviceOrdinal;
        _hipContext = hipContext;
        _freeAction = freeAction;
        _underlyingResource = underlyingResource;
        _backendState = backendState;
    }

    private static GpuBackendKind InferBackendKind(GpuDeviceType deviceType, IDisposable? underlyingResource)
    {
        if (underlyingResource is VulkanDeviceBuffer)
            return GpuBackendKind.Vulkan;

        return deviceType switch
        {
            GpuDeviceType.NvidiaDiscrete => GpuBackendKind.Cuda,
            GpuDeviceType.AppleSiliconMetal => GpuBackendKind.Metal,
            _ => GpuBackendKind.Unknown
        };
    }

    private static readonly Lock s_cudaLock = new();
    private static IntPtr s_cudaContext;

    /// <summary>
    /// Ensures that an NVIDIA CUDA context is active on the current thread.
    /// </summary>
    public static void EnsureCudaContext()
    {
        if (!CuDriver.IsAvailable()) return;

        if (CuDriver.CtxGetCurrent(out IntPtr current) == 0 && current != IntPtr.Zero)
        {
            return;
        }

        lock (s_cudaLock)
        {
            if (CuDriver.CtxGetCurrent(out current) == 0 && current != IntPtr.Zero)
            {
                return;
            }

            if (s_cudaContext != IntPtr.Zero)
            {
                CuDriver.CtxSetCurrent(s_cudaContext);
                return;
            }

            if (CuDriver.Init(0) != 0) return;
            if (CuDriver.DeviceGetCount(out int count) != 0 || count == 0) return;
            if (CuDriver.DeviceGet(out int dev, 0) != 0) return;

            if (CuDriver.CtxCreate(out s_cudaContext, 0, dev) == 0)
            {
                CuDriver.CtxSetCurrent(s_cudaContext);
            }
        }
    }

    /// <summary>
    /// Allocates device-resident VRAM on the NVIDIA CUDA driver.
    /// </summary>
    public static GpuBuffer<T> AllocateCuda(int elementCount)
    {
        if (elementCount < 0)
            throw new ArgumentOutOfRangeException(nameof(elementCount), "Element count must be non-negative.");
        if (!CuDriver.IsAvailable())
            throw new PlatformNotSupportedException("NVIDIA CUDA driver is unavailable.");

        EnsureCudaContext();

        nuint bytes = (nuint)(Math.Max(1UL, (ulong)elementCount * (ulong)sizeof(T)));
        int res = CuDriver.MemAlloc(out IntPtr dptr, bytes);
        if (res != 0 || dptr == IntPtr.Zero)
            throw new OutOfMemoryException($"Failed to allocate {bytes} bytes in CUDA VRAM. Error: {res}");

        return new GpuBuffer<T>(
            dptr,
            (ulong)dptr,
            elementCount,
            GpuDeviceType.NvidiaDiscrete,
            GpuBackendKind.Cuda,
            deviceOrdinal: 0,
            hipContext: IntPtr.Zero,
            ptr =>
            {
                if (CuDriver.IsAvailable())
                {
                    EnsureCudaContext();
                    CuDriver.MemFree(ptr);
                }
            });
    }

    /// <summary>
    /// Allocates device-resident VRAM on the AMD ROCm / HIP driver (<c>hipMalloc</c>).
    /// </summary>
    public static GpuBuffer<T> AllocateHip(int elementCount, int deviceOrdinal = 0)
    {
        if (elementCount < 0)
            throw new ArgumentOutOfRangeException(nameof(elementCount), "Element count must be non-negative.");
        if (deviceOrdinal < 0)
            throw new ArgumentOutOfRangeException(nameof(deviceOrdinal), "Device ordinal must be non-negative.");
        if (!HipDriver.IsAvailable())
            throw new PlatformNotSupportedException("AMD HIP driver is unavailable.");

        HipDriver.Check(HipDriver.Init(0), "hipInit");
        HipDriver.Check(HipDriver.GetDeviceCount(out int count), "hipGetDeviceCount");
        if (deviceOrdinal >= count)
            throw new ArgumentOutOfRangeException(nameof(deviceOrdinal), $"Requested HIP device {deviceOrdinal}, but system has {count} device(s).");

        HipDriver.Check(HipDriver.DeviceGet(out int dev, deviceOrdinal), "hipDeviceGet");
        HipDriver.Check(HipDriver.SetDevice(dev), "hipSetDevice");
        HipDriver.CtxGetCurrent(out IntPtr currentCtx);

        bool isApu = HipDriver.IsIntegratedApu(dev);
        return AllocateHipCore(elementCount, dev, currentCtx, isApu ? GpuDeviceType.AmdIntegratedApu : GpuDeviceType.AmdDiscrete);
    }

    /// <summary>
    /// Allocates device-resident VRAM on an initialized <see cref="AmdRdnaEngine"/> (<c>hipMalloc</c>).
    /// </summary>
    public static GpuBuffer<T> AllocateHip(AmdRdnaEngine engine, int elementCount)
    {
        ArgumentNullException.ThrowIfNull(engine);
        if (!engine.IsInitialized)
            throw new InvalidOperationException("AmdRdnaEngine must be initialized before allocating buffers.");
        if (elementCount < 0)
            throw new ArgumentOutOfRangeException(nameof(elementCount), "Element count must be non-negative.");

        if (engine.ContextHandle != IntPtr.Zero)
        {
            HipDriver.CtxSetCurrent(engine.ContextHandle);
        }
        else
        {
            HipDriver.SetDevice(engine.DeviceOrdinal);
        }

        return AllocateHipCore(elementCount, engine.DeviceOrdinal, engine.ContextHandle, engine.DeviceInfo.DeviceType);
    }

    private static GpuBuffer<T> AllocateHipCore(int elementCount, int deviceOrdinal, IntPtr hipContext, GpuDeviceType deviceType)
    {
        nuint bytes = (nuint)Math.Max(1UL, (ulong)elementCount * (ulong)sizeof(T));
        int res = HipDriver.Malloc(out IntPtr dptr, bytes);
        if (res != 0 || dptr == IntPtr.Zero)
            throw new OutOfMemoryException($"Failed to allocate {bytes} bytes in AMD HIP memory. Error: {res}");

        return new GpuBuffer<T>(
            dptr,
            (ulong)dptr,
            elementCount,
            deviceType,
            GpuBackendKind.Hip,
            deviceOrdinal,
            hipContext,
            ptr =>
            {
                if (HipDriver.IsAvailable())
                {
                    if (hipContext != IntPtr.Zero)
                        HipDriver.CtxSetCurrent(hipContext);
                    else
                        HipDriver.SetDevice(deviceOrdinal);
                    HipDriver.Free(ptr);
                }
            });
    }

    /// <summary>
    /// Allocates a topology-optimal Vulkan device buffer on a <see cref="VulkanContext"/>.
    /// </summary>
    public static GpuBuffer<T> AllocateVulkan(
        VulkanContext context,
        int elementCount,
        uint usage = VulkanDriver.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)
    {
        ArgumentNullException.ThrowIfNull(context);
        if (elementCount < 0)
            throw new ArgumentOutOfRangeException(nameof(elementCount), "Element count must be non-negative.");

        ulong bytes = checked((ulong)elementCount * (ulong)sizeof(T));
        VulkanDeviceBuffer vkBuf = context.AllocateDeviceBufferHandle(bytes, usage);
        GpuDeviceType deviceType = ClassifyVulkanDeviceType(context);

        return new GpuBuffer<T>(
            vkBuf.BufferHandle,
            vkBuf.DeviceAddress,
            elementCount,
            deviceType,
            GpuBackendKind.Vulkan,
            context.DeviceOrdinal,
            hipContext: IntPtr.Zero,
            freeAction: null,
            underlyingResource: vkBuf,
            backendState: context);
    }

    /// <summary>
    /// Allocates a topology-optimal Vulkan device buffer on an initialized <see cref="VulkanEngine"/>.
    /// </summary>
    public static GpuBuffer<T> AllocateVulkan(
        VulkanEngine engine,
        int elementCount,
        uint usage = VulkanDriver.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)
    {
        ArgumentNullException.ThrowIfNull(engine);
        if (!engine.IsInitialized)
            throw new InvalidOperationException("VulkanEngine must be initialized before allocating buffers.");
        if (elementCount < 0)
            throw new ArgumentOutOfRangeException(nameof(elementCount), "Element count must be non-negative.");

        ulong bytes = checked((ulong)elementCount * (ulong)sizeof(T));
        VulkanDeviceBuffer vkBuf = engine.AllocateDeviceBuffer<T>(elementCount, usage);

        return new GpuBuffer<T>(
            vkBuf.BufferHandle,
            vkBuf.DeviceAddress,
            elementCount,
            engine.DeviceInfo.DeviceType,
            GpuBackendKind.Vulkan,
            engine.Context.DeviceOrdinal,
            hipContext: IntPtr.Zero,
            freeAction: null,
            underlyingResource: vkBuf,
            backendState: engine.Context);
    }

    /// <summary>
    /// Creates a non-owning <see cref="GpuBuffer{T}"/> view over a 2 MiB-aligned <see cref="VulkanMegaArena"/> slice.
    /// Disposing the returned buffer detaches the view without freeing the parent slab.
    /// </summary>
    public static GpuBuffer<T> FromVulkanSlice(
        VulkanContext context,
        VulkanBufferSlice slice,
        int elementCount,
        GpuDeviceType deviceType = GpuDeviceType.VulkanGeneric)
    {
        ArgumentNullException.ThrowIfNull(context);
        if (elementCount < 0)
            throw new ArgumentOutOfRangeException(nameof(elementCount), "Element count must be non-negative.");
        if (!slice.IsValid)
            throw new ArgumentException("VulkanBufferSlice is invalid.", nameof(slice));

        ulong requiredBytes = checked((ulong)elementCount * (ulong)sizeof(T));
        if (requiredBytes > slice.SizeBytes)
            throw new ArgumentOutOfRangeException(nameof(elementCount), $"Requested {requiredBytes} bytes exceeds Vulkan slice capacity ({slice.SizeBytes} bytes).");

        GpuDeviceType resolvedType = deviceType == GpuDeviceType.VulkanGeneric
            ? ClassifyVulkanDeviceType(context)
            : deviceType;

        return new GpuBuffer<T>(
            slice.BufferHandle,
            slice.DeviceAddress,
            elementCount,
            resolvedType,
            GpuBackendKind.Vulkan,
            context.DeviceOrdinal,
            hipContext: IntPtr.Zero,
            freeAction: null,
            underlyingResource: null,
            backendState: new VulkanSliceBacking(context, slice));
    }

    /// <summary>
    /// Allocates device-resident VRAM on a Direct3D 12 device default heap (D3D12_HEAP_TYPE_DEFAULT).
    /// </summary>
    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    public static GpuBuffer<T> AllocateD3D12(ID3D12Device device, int elementCount, ResourceFlags flags = ResourceFlags.None)
    {
        ArgumentNullException.ThrowIfNull(device, nameof(device));
        if (elementCount < 0)
            throw new ArgumentOutOfRangeException(nameof(elementCount), "Element count must be non-negative.");

        ulong bytes = Math.Max(4UL, checked((ulong)elementCount * (ulong)sizeof(T)));
        var desc = ResourceDescription.Buffer(bytes, flags);
        var heapProps = new HeapProperties(HeapType.Default);
        var resource = device.CreateCommittedResource(heapProps, HeapFlags.None, desc, ResourceStates.Common);

        return new GpuBuffer<T>(
            IntPtr.Zero,
            resource.GPUVirtualAddress,
            elementCount,
            GpuDeviceType.DirectMlGeneric,
            GpuBackendKind.D3D12,
            deviceOrdinal: 0,
            hipContext: IntPtr.Zero,
            _ => resource.Dispose(),
            resource,
            backendState: device);
    }

    /// <summary>
    /// Allocates device-resident VRAM on an initialized <see cref="D3D12ComputeEngine"/> default heap.
    /// </summary>
    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    public static GpuBuffer<T> AllocateD3D12(D3D12ComputeEngine engine, int elementCount, ResourceFlags flags = ResourceFlags.AllowUnorderedAccess)
    {
        ArgumentNullException.ThrowIfNull(engine);
        if (!engine.IsInitialized)
            throw new InvalidOperationException("D3D12ComputeEngine must be initialized before allocating buffers.");
        if (elementCount < 0)
            throw new ArgumentOutOfRangeException(nameof(elementCount), "Element count must be non-negative.");

        ulong bytes = Math.Max(4UL, checked((ulong)elementCount * (ulong)sizeof(T)));
        var resource = engine.AllocateDeviceBuffer(bytes, flags);

        return new GpuBuffer<T>(
            IntPtr.Zero,
            resource.GPUVirtualAddress,
            elementCount,
            engine.DeviceInfo.DeviceType,
            GpuBackendKind.D3D12,
            deviceOrdinal: 0,
            hipContext: IntPtr.Zero,
            _ => resource.Dispose(),
            resource,
            backendState: engine.Device);
    }

    /// <summary>
    /// Allocates a zero-copy <c>MTLStorageModeShared</c> buffer on an initialized <see cref="MetalComputeEngine"/>.
    /// </summary>
    public static GpuBuffer<T> AllocateMetal(MetalComputeEngine engine, int elementCount)
    {
        ArgumentNullException.ThrowIfNull(engine);
        return engine.AllocateSharedBuffer<T>(elementCount);
    }

    /// <summary>
    /// Allocates and initializes a zero-copy <c>MTLStorageModeShared</c> buffer on an initialized <see cref="MetalComputeEngine"/>.
    /// </summary>
    public static GpuBuffer<T> AllocateMetal(MetalComputeEngine engine, ReadOnlySpan<T> initialData)
    {
        ArgumentNullException.ThrowIfNull(engine);
        return engine.AllocateSharedBuffer(initialData);
    }

    /// <summary>
    /// Polymorphically allocates a <see cref="GpuBuffer{T}"/> on any supported initialized <see cref="IGpuEngine"/>.
    /// </summary>
    public static GpuBuffer<T> Allocate(IGpuEngine engine, int elementCount)
    {
        ArgumentNullException.ThrowIfNull(engine);
        if (!engine.IsInitialized)
            throw new InvalidOperationException($"Engine '{engine.GetType().Name}' must be initialized before allocating buffers.");
        if (elementCount < 0)
            throw new ArgumentOutOfRangeException(nameof(elementCount), "Element count must be non-negative.");

        switch (engine)
        {
            case NvidiaSassEngine:
                return AllocateCuda(elementCount);
            case AmdRdnaEngine amd:
                return AllocateHip(amd, elementCount);
            case VulkanEngine vk:
                return AllocateVulkan(vk, elementCount);
            case D3D12ComputeEngine d3d:
                if (!OperatingSystem.IsWindows())
                    throw new PlatformNotSupportedException("Direct3D 12 Compute is only supported on Windows.");
                return AllocateD3D12Windows(d3d, elementCount);
            case MetalComputeEngine metal:
                return AllocateMetal(metal, elementCount);
            case HeterogeneousEngine het:
                return Allocate(het.Nvidia, elementCount);
            default:
                throw new NotSupportedException($"Polymorphic GpuBuffer allocation is not supported for engine type '{engine.GetType().Name}'.");
        }
    }

    /// <summary>
    /// Polymorphically allocates a <see cref="GpuBuffer{T}"/> on <paramref name="engine"/> and populates it from <paramref name="initialData"/>.
    /// </summary>
    public static GpuBuffer<T> Allocate(IGpuEngine engine, ReadOnlySpan<T> initialData)
    {
        var buffer = Allocate(engine, initialData.Length);
        try
        {
            if (!initialData.IsEmpty)
            {
                buffer.CopyFromHost(initialData);
            }
            return buffer;
        }
        catch
        {
            buffer.Dispose();
            throw;
        }
    }

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static GpuBuffer<T> AllocateD3D12Windows(D3D12ComputeEngine engine, int elementCount)
        => AllocateD3D12(engine, elementCount, ResourceFlags.AllowUnorderedAccess);

    /// <summary>
    /// Uploads host data into GPU device memory across the active backend.
    /// </summary>
    public void CopyFromHost(ReadOnlySpan<T> hostSpan, IntPtr stream = default)
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        if (hostSpan.Length != _elementCount)
            throw new ArgumentException($"Host span length ({hostSpan.Length}) does not match buffer element count ({_elementCount}).");

        CopyFromHostCore(hostSpan, dstElementOffset: 0, stream);
    }

    /// <summary>
    /// Uploads host data into this GPU device buffer starting at <paramref name="dstElementOffset"/>.
    /// </summary>
    public void CopyFromHost(ReadOnlySpan<T> hostSpan, int dstElementOffset, IntPtr stream = default)
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        if ((uint)dstElementOffset > (uint)_elementCount || hostSpan.Length > _elementCount - dstElementOffset)
            throw new ArgumentOutOfRangeException(nameof(dstElementOffset), $"Upload range [{dstElementOffset}..{dstElementOffset + hostSpan.Length}) exceeds buffer capacity ({_elementCount} elements).");

        CopyFromHostCore(hostSpan, dstElementOffset, stream);
    }

    private void CopyFromHostCore(ReadOnlySpan<T> hostSpan, int dstElementOffset, IntPtr stream)
    {
        if (hostSpan.IsEmpty) return;

        nuint byteCount = checked((nuint)((ulong)hostSpan.Length * (ulong)sizeof(T)));
        nuint dstByteOffset = checked((nuint)((ulong)dstElementOffset * (ulong)sizeof(T)));

        fixed (T* pHost = hostSpan)
        {
            switch (_backendKind)
            {
                case GpuBackendKind.Cuda:
                    CopyFromHostCuda(pHost, dstByteOffset, byteCount, stream);
                    break;
                case GpuBackendKind.Hip:
                    CopyFromHostHip(pHost, dstByteOffset, byteCount, stream);
                    break;
                case GpuBackendKind.Vulkan:
                    CopyFromHostVulkan((IntPtr)pHost, (ulong)dstByteOffset, (ulong)byteCount);
                    break;
                case GpuBackendKind.D3D12:
                    if (!OperatingSystem.IsWindows())
                        throw new PlatformNotSupportedException("Direct3D 12 transfers are only supported on Windows.");
                    CopyFromHostD3D12((IntPtr)pHost, (ulong)dstByteOffset, (ulong)byteCount);
                    break;
                case GpuBackendKind.Metal:
                case GpuBackendKind.HostMapped:
                    if (_devicePointer == IntPtr.Zero)
                        throw new InvalidOperationException("Host-mapped / Metal buffer has a null device pointer.");
                    Buffer.MemoryCopy(pHost, (byte*)_devicePointer + dstByteOffset, byteCount, byteCount);
                    break;
                default:
                    throw new NotSupportedException($"Direct host copy not supported for device type {_deviceType} (backend {_backendKind}).");
            }
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void CopyFromHostCuda(T* pHost, nuint dstByteOffset, nuint byteCount, IntPtr stream)
    {
        if (!CuDriver.IsAvailable())
            throw new PlatformNotSupportedException("NVIDIA CUDA driver is unavailable.");

        EnsureCudaContext();
        IntPtr dstPtr = (IntPtr)((byte*)_devicePointer + dstByteOffset);
        if (stream == IntPtr.Zero)
        {
            CuDriver.Check(CuDriver.MemcpyHtoD(dstPtr, (IntPtr)pHost, byteCount), "cuMemcpyHtoD");
        }
        else
        {
            CuDriver.Check(CuDriver.MemcpyHtoDAsync(dstPtr, (IntPtr)pHost, byteCount, stream), "cuMemcpyHtoDAsync");
            // Wait before exiting the fixed block so the managed host span stays pinned until DMA completes.
            CuDriver.Check(CuDriver.StreamSynchronize(stream), "cuStreamSynchronize");
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void CopyFromHostHip(T* pHost, nuint dstByteOffset, nuint byteCount, IntPtr stream)
    {
        if (!HipDriver.IsAvailable())
            throw new PlatformNotSupportedException("AMD HIP driver is unavailable.");

        EnsureHipCurrency();
        IntPtr dstPtr = (IntPtr)((byte*)_devicePointer + dstByteOffset);
        if (stream == IntPtr.Zero)
        {
            HipDriver.Check(HipDriver.MemcpyHtoD(dstPtr, (IntPtr)pHost, byteCount), "hipMemcpyHtoD");
            HipDriver.Check(HipDriver.DeviceSynchronize(), "hipDeviceSynchronize");
        }
        else
        {
            HipDriver.Check(HipDriver.MemcpyHtoDAsync(dstPtr, (IntPtr)pHost, byteCount, stream), "hipMemcpyHtoDAsync");
            // Wait before exiting the fixed block so the managed host span stays pinned until DMA completes.
            HipDriver.Check(HipDriver.StreamSynchronize(stream), "hipStreamSynchronize");
        }
    }

    private void CopyFromHostVulkan(IntPtr pHost, ulong dstByteOffset, ulong byteCount)
    {
        if (_backendState is VulkanSliceBacking sliceBacking)
        {
            VulkanBufferSlice slice = sliceBacking.Slice;
            if (dstByteOffset + byteCount > slice.SizeBytes)
                throw new ArgumentOutOfRangeException(nameof(dstByteOffset), "Upload exceeds VulkanMegaArena slice bounds.");

            if (slice.IsPersistentlyMapped)
            {
                Buffer.MemoryCopy((void*)pHost, (byte*)slice.MappedPointer + dstByteOffset, byteCount, byteCount);
            }
            else if (slice.IsHostVisible)
            {
                sliceBacking.Context.CopyToBuffer(slice.MemoryHandle, pHost, byteCount, slice.Offset + dstByteOffset);
            }
            else
            {
                sliceBacking.Context.UploadViaStaging(slice.BufferHandle, pHost, byteCount, slice.Offset + dstByteOffset);
            }
            return;
        }

        if (_underlyingResource is VulkanDeviceBuffer vkBuf)
        {
            vkBuf.Context.UploadDeviceBuffer(vkBuf.BufferHandle, vkBuf.MemoryHandle, vkBuf.IsHostVisible, pHost, byteCount, dstByteOffset);
            return;
        }

        throw new InvalidOperationException("Vulkan GpuBuffer does not hold a valid VulkanDeviceBuffer or VulkanBufferSlice backing.");
    }

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void CopyFromHostD3D12(IntPtr pHost, ulong dstByteOffset, ulong byteCount)
    {
        if (_underlyingResource is not ID3D12Resource resource || _backendState is not ID3D12Device device)
            throw new InvalidOperationException("D3D12 GpuBuffer does not hold a valid ID3D12Resource and ID3D12Device.");

        D3D12TransferContext.GetOrCreate(device).Upload(resource, pHost, byteCount, dstByteOffset);
    }

    /// <summary>
    /// Downloads GPU device memory back to host memory across the active backend.
    /// </summary>
    public void CopyToHost(Span<T> hostSpan, IntPtr stream = default)
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        if (hostSpan.Length != _elementCount)
            throw new ArgumentException($"Host span length ({hostSpan.Length}) does not match buffer element count ({_elementCount}).");

        CopyToHostCore(hostSpan, srcElementOffset: 0, stream);
    }

    /// <summary>
    /// Downloads GPU device memory starting at <paramref name="srcElementOffset"/> into <paramref name="hostSpan"/>.
    /// </summary>
    public void CopyToHost(Span<T> hostSpan, int srcElementOffset, IntPtr stream = default)
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        if ((uint)srcElementOffset > (uint)_elementCount || hostSpan.Length > _elementCount - srcElementOffset)
            throw new ArgumentOutOfRangeException(nameof(srcElementOffset), $"Download range [{srcElementOffset}..{srcElementOffset + hostSpan.Length}) exceeds buffer capacity ({_elementCount} elements).");

        CopyToHostCore(hostSpan, srcElementOffset, stream);
    }

    private void CopyToHostCore(Span<T> hostSpan, int srcElementOffset, IntPtr stream)
    {
        if (hostSpan.IsEmpty) return;

        nuint byteCount = checked((nuint)((ulong)hostSpan.Length * (ulong)sizeof(T)));
        nuint srcByteOffset = checked((nuint)((ulong)srcElementOffset * (ulong)sizeof(T)));

        fixed (T* pHost = hostSpan)
        {
            switch (_backendKind)
            {
                case GpuBackendKind.Cuda:
                    CopyToHostCuda(pHost, srcByteOffset, byteCount, stream);
                    break;
                case GpuBackendKind.Hip:
                    CopyToHostHip(pHost, srcByteOffset, byteCount, stream);
                    break;
                case GpuBackendKind.Vulkan:
                    CopyToHostVulkan((IntPtr)pHost, (ulong)srcByteOffset, (ulong)byteCount);
                    break;
                case GpuBackendKind.D3D12:
                    if (!OperatingSystem.IsWindows())
                        throw new PlatformNotSupportedException("Direct3D 12 transfers are only supported on Windows.");
                    CopyToHostD3D12((IntPtr)pHost, (ulong)srcByteOffset, (ulong)byteCount);
                    break;
                case GpuBackendKind.Metal:
                    if (_devicePointer == IntPtr.Zero)
                        throw new InvalidOperationException("Metal buffer has a null shared contents pointer.");
                    if (_backendState is MetalComputeEngine metalEngine && metalEngine.IsInitialized)
                    {
                        metalEngine.Synchronize();
                    }
                    Buffer.MemoryCopy((byte*)_devicePointer + srcByteOffset, pHost, byteCount, byteCount);
                    break;
                case GpuBackendKind.HostMapped:
                    if (_devicePointer == IntPtr.Zero)
                        throw new InvalidOperationException("Host-mapped buffer has a null pointer.");
                    Buffer.MemoryCopy((byte*)_devicePointer + srcByteOffset, pHost, byteCount, byteCount);
                    break;
                default:
                    throw new NotSupportedException($"Direct host download not supported for device type {_deviceType} (backend {_backendKind}).");
            }
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void CopyToHostCuda(T* pHost, nuint srcByteOffset, nuint byteCount, IntPtr stream)
    {
        if (!CuDriver.IsAvailable())
            throw new PlatformNotSupportedException("NVIDIA CUDA driver is unavailable.");

        EnsureCudaContext();
        IntPtr srcPtr = (IntPtr)((byte*)_devicePointer + srcByteOffset);
        if (stream == IntPtr.Zero)
        {
            CuDriver.Check(CuDriver.MemcpyDtoH((IntPtr)pHost, srcPtr, byteCount), "cuMemcpyDtoH");
        }
        else
        {
            CuDriver.Check(CuDriver.MemcpyDtoHAsync((IntPtr)pHost, srcPtr, byteCount, stream), "cuMemcpyDtoHAsync");
            // Wait before exiting the fixed block so the managed host span stays pinned until DMA completes.
            CuDriver.Check(CuDriver.StreamSynchronize(stream), "cuStreamSynchronize");
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void CopyToHostHip(T* pHost, nuint srcByteOffset, nuint byteCount, IntPtr stream)
    {
        if (!HipDriver.IsAvailable())
            throw new PlatformNotSupportedException("AMD HIP driver is unavailable.");

        EnsureHipCurrency();
        IntPtr srcPtr = (IntPtr)((byte*)_devicePointer + srcByteOffset);
        if (stream == IntPtr.Zero)
        {
            HipDriver.Check(HipDriver.MemcpyDtoH((IntPtr)pHost, srcPtr, byteCount), "hipMemcpyDtoH");
            HipDriver.Check(HipDriver.DeviceSynchronize(), "hipDeviceSynchronize");
        }
        else
        {
            HipDriver.Check(HipDriver.MemcpyDtoHAsync((IntPtr)pHost, srcPtr, byteCount, stream), "hipMemcpyDtoHAsync");
            // Wait before exiting the fixed block so the managed host span stays pinned until DMA completes.
            HipDriver.Check(HipDriver.StreamSynchronize(stream), "hipStreamSynchronize");
        }
    }

    private void CopyToHostVulkan(IntPtr pHost, ulong srcByteOffset, ulong byteCount)
    {
        if (_backendState is VulkanSliceBacking sliceBacking)
        {
            VulkanBufferSlice slice = sliceBacking.Slice;
            if (srcByteOffset + byteCount > slice.SizeBytes)
                throw new ArgumentOutOfRangeException(nameof(srcByteOffset), "Download exceeds VulkanMegaArena slice bounds.");

            if (slice.IsPersistentlyMapped)
            {
                Buffer.MemoryCopy((byte*)slice.MappedPointer + srcByteOffset, (void*)pHost, byteCount, byteCount);
            }
            else if (slice.IsHostVisible)
            {
                sliceBacking.Context.CopyFromBuffer(pHost, slice.MemoryHandle, byteCount, slice.Offset + srcByteOffset);
            }
            else
            {
                sliceBacking.Context.DownloadViaStaging(pHost, slice.BufferHandle, byteCount, slice.Offset + srcByteOffset);
            }
            return;
        }

        if (_underlyingResource is VulkanDeviceBuffer vkBuf)
        {
            vkBuf.Context.DownloadDeviceBuffer(pHost, vkBuf.BufferHandle, vkBuf.MemoryHandle, vkBuf.IsHostVisible, byteCount, srcByteOffset, vkBuf.IsHostCached);
            return;
        }

        throw new InvalidOperationException("Vulkan GpuBuffer does not hold a valid VulkanDeviceBuffer or VulkanBufferSlice backing.");
    }

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void CopyToHostD3D12(IntPtr pHost, ulong srcByteOffset, ulong byteCount)
    {
        if (_underlyingResource is not ID3D12Resource resource || _backendState is not ID3D12Device device)
            throw new InvalidOperationException("D3D12 GpuBuffer does not hold a valid ID3D12Resource and ID3D12Device.");

        D3D12TransferContext.GetOrCreate(device).Download(pHost, resource, byteCount, srcByteOffset);
    }

    /// <summary>
    /// Performs pure GPU-to-GPU device memory copy in resident VRAM without host transfer.
    /// </summary>
    public void CopyFromDevice(GpuBuffer<T> source, IntPtr stream = default)
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        ArgumentNullException.ThrowIfNull(source, nameof(source));
        ObjectDisposedException.ThrowIf(source.IsDisposed, source);
        if (source.ElementCount != _elementCount)
            throw new ArgumentException($"Source element count ({source.ElementCount}) does not match destination element count ({_elementCount}).");

        CopyFromDeviceCore(source, srcElementOffset: 0, dstElementOffset: 0, _elementCount, stream);
    }

    /// <summary>
    /// Performs a sliced GPU-to-GPU device memory copy of <paramref name="elementCount"/> elements
    /// from <paramref name="source"/> at <paramref name="srcElementOffset"/> to this buffer at <paramref name="dstElementOffset"/>.
    /// </summary>
    public void CopyFromDevice(
        GpuBuffer<T> source,
        int srcElementOffset,
        int dstElementOffset,
        int elementCount,
        IntPtr stream = default)
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        ArgumentNullException.ThrowIfNull(source, nameof(source));
        ObjectDisposedException.ThrowIf(source.IsDisposed, source);
        if (elementCount < 0)
            throw new ArgumentOutOfRangeException(nameof(elementCount), "Element count must be non-negative.");
        if ((uint)srcElementOffset > (uint)source.ElementCount || elementCount > source.ElementCount - srcElementOffset)
            throw new ArgumentOutOfRangeException(nameof(srcElementOffset), "Source slice exceeds source buffer bounds.");
        if ((uint)dstElementOffset > (uint)_elementCount || elementCount > _elementCount - dstElementOffset)
            throw new ArgumentOutOfRangeException(nameof(dstElementOffset), "Destination slice exceeds destination buffer bounds.");

        CopyFromDeviceCore(source, srcElementOffset, dstElementOffset, elementCount, stream);
    }

    private void CopyFromDeviceCore(
        GpuBuffer<T> source,
        int srcElementOffset,
        int dstElementOffset,
        int elementCount,
        IntPtr stream)
    {
        if (elementCount == 0) return;

        if (_backendKind != source._backendKind || _backendKind == GpuBackendKind.Unknown)
            throw new NotSupportedException($"GPU-to-GPU copy not supported between device types {_deviceType} ({_backendKind}) and {source.DeviceType} ({source._backendKind}).");

        nuint byteCount = checked((nuint)((ulong)elementCount * (ulong)sizeof(T)));
        nuint srcByteOffset = checked((nuint)((ulong)srcElementOffset * (ulong)sizeof(T)));
        nuint dstByteOffset = checked((nuint)((ulong)dstElementOffset * (ulong)sizeof(T)));

        switch (_backendKind)
        {
            case GpuBackendKind.Cuda:
                CopyFromDeviceCuda(source, srcByteOffset, dstByteOffset, byteCount, stream);
                break;
            case GpuBackendKind.Hip:
                CopyFromDeviceHip(source, srcByteOffset, dstByteOffset, byteCount, stream);
                break;
            case GpuBackendKind.Vulkan:
                CopyFromDeviceVulkan(source, (ulong)srcByteOffset, (ulong)dstByteOffset, (ulong)byteCount);
                break;
            case GpuBackendKind.D3D12:
                if (!OperatingSystem.IsWindows())
                    throw new PlatformNotSupportedException("Direct3D 12 transfers are only supported on Windows.");
                CopyFromDeviceD3D12(source, (ulong)srcByteOffset, (ulong)dstByteOffset, (ulong)byteCount);
                break;
            case GpuBackendKind.Metal:
                if (_devicePointer == IntPtr.Zero || source._devicePointer == IntPtr.Zero)
                    throw new InvalidOperationException("Metal buffer has a null shared contents pointer.");
                if (source._backendState is MetalComputeEngine srcMetal && srcMetal.IsInitialized)
                {
                    srcMetal.Synchronize();
                }
                Buffer.MemoryCopy((byte*)source._devicePointer + srcByteOffset, (byte*)_devicePointer + dstByteOffset, byteCount, byteCount);
                break;
            case GpuBackendKind.HostMapped:
                if (_devicePointer == IntPtr.Zero || source._devicePointer == IntPtr.Zero)
                    throw new InvalidOperationException("Host-mapped buffer has a null pointer.");
                Buffer.MemoryCopy((byte*)source._devicePointer + srcByteOffset, (byte*)_devicePointer + dstByteOffset, byteCount, byteCount);
                break;
            default:
                throw new NotSupportedException($"GPU-to-GPU copy not supported between device types {_deviceType} and {source.DeviceType}.");
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void CopyFromDeviceCuda(GpuBuffer<T> source, nuint srcByteOffset, nuint dstByteOffset, nuint byteCount, IntPtr stream)
    {
        if (!CuDriver.IsAvailable())
            throw new PlatformNotSupportedException("NVIDIA CUDA driver is unavailable.");

        EnsureCudaContext();
        IntPtr dstPtr = (IntPtr)((byte*)_devicePointer + dstByteOffset);
        IntPtr srcPtr = (IntPtr)((byte*)source.DevicePointer + srcByteOffset);
        if (stream == IntPtr.Zero)
        {
            CuDriver.Check(CuDriver.MemcpyDtoD(dstPtr, srcPtr, byteCount), "cuMemcpyDtoD");
        }
        else
        {
            CuDriver.Check(CuDriver.MemcpyDtoDAsync(dstPtr, srcPtr, byteCount, stream), "cuMemcpyDtoDAsync");
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void CopyFromDeviceHip(GpuBuffer<T> source, nuint srcByteOffset, nuint dstByteOffset, nuint byteCount, IntPtr stream)
    {
        if (!HipDriver.IsAvailable())
            throw new PlatformNotSupportedException("AMD HIP driver is unavailable.");

        EnsureHipCurrency();
        IntPtr dstPtr = (IntPtr)((byte*)_devicePointer + dstByteOffset);
        IntPtr srcPtr = (IntPtr)((byte*)source.DevicePointer + srcByteOffset);
        if (stream == IntPtr.Zero)
        {
            HipDriver.Check(HipDriver.MemcpyDtoD(dstPtr, srcPtr, byteCount), "hipMemcpyDtoD");
            HipDriver.Check(HipDriver.DeviceSynchronize(), "hipDeviceSynchronize");
        }
        else
        {
            HipDriver.Check(HipDriver.MemcpyDtoDAsync(dstPtr, srcPtr, byteCount, stream), "hipMemcpyDtoDAsync");
        }
    }

    private void CopyFromDeviceVulkan(GpuBuffer<T> source, ulong srcByteOffset, ulong dstByteOffset, ulong byteCount)
    {
        (VulkanContext dstCtx, IntPtr dstHandle, ulong dstBaseOffset, ulong dstCapacity) = ResolveVulkanEndpoint(this);
        (VulkanContext srcCtx, IntPtr srcHandle, ulong srcBaseOffset, ulong srcCapacity) = ResolveVulkanEndpoint(source);

        if (!ReferenceEquals(dstCtx, srcCtx))
            throw new NotSupportedException("GPU-to-GPU copy is only supported between Vulkan buffers created on the same VulkanContext.");
        if (srcByteOffset + byteCount > srcCapacity)
            throw new ArgumentOutOfRangeException(nameof(srcByteOffset), "Source copy range exceeds Vulkan buffer/slice bounds.");
        if (dstByteOffset + byteCount > dstCapacity)
            throw new ArgumentOutOfRangeException(nameof(dstByteOffset), "Destination copy range exceeds Vulkan buffer/slice bounds.");

        dstCtx.CopyDeviceBuffer(dstHandle, srcHandle, byteCount, dstBaseOffset + dstByteOffset, srcBaseOffset + srcByteOffset);
    }

    private static (VulkanContext Context, IntPtr BufferHandle, ulong BaseOffset, ulong Capacity) ResolveVulkanEndpoint(GpuBuffer<T> buffer)
    {
        if (buffer._backendState is VulkanSliceBacking sb)
            return (sb.Context, sb.Slice.BufferHandle, sb.Slice.Offset, sb.Slice.SizeBytes);
        if (buffer._underlyingResource is VulkanDeviceBuffer vb)
            return (vb.Context, vb.BufferHandle, 0UL, vb.SizeBytes);
        throw new InvalidOperationException("Vulkan GpuBuffer does not hold a valid VulkanDeviceBuffer or VulkanBufferSlice backing.");
    }

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void CopyFromDeviceD3D12(GpuBuffer<T> source, ulong srcByteOffset, ulong dstByteOffset, ulong byteCount)
    {
        if (_underlyingResource is not ID3D12Resource dstResource || _backendState is not ID3D12Device dstDevice ||
            source._underlyingResource is not ID3D12Resource srcResource || source._backendState is not ID3D12Device srcDevice)
        {
            throw new InvalidOperationException("D3D12 GpuBuffer does not hold valid ID3D12Resource / ID3D12Device instances.");
        }

        if (dstDevice.NativePointer != srcDevice.NativePointer)
            throw new NotSupportedException("GPU-to-GPU copy is only supported between Direct3D 12 buffers on the same ID3D12Device.");

        D3D12TransferContext.GetOrCreate(dstDevice).CopyDeviceToDevice(dstResource, srcResource, byteCount, dstByteOffset, srcByteOffset);
    }

    private void EnsureHipCurrency()
    {
        if (_hipContext != IntPtr.Zero)
        {
            HipDriver.CtxSetCurrent(_hipContext);
        }
        else
        {
            HipDriver.SetDevice(_deviceOrdinal);
        }
    }

    private static GpuDeviceType ClassifyVulkanDeviceType(VulkanContext context)
    {
        string lower = context.DeviceName.ToLowerInvariant();
        bool isIntegrated = context.PhysicalDeviceType == VulkanDriver.VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
                            lower.Contains("890m") || lower.Contains("880m") ||
                            lower.Contains("780m") || lower.Contains("760m") ||
                            lower.Contains("680m") || lower.Contains("660m") ||
                            lower.Contains("apu");

        if (context.VendorId == 0x10DE || lower.Contains("nvidia") || lower.Contains("geforce") || lower.Contains("rtx"))
            return GpuDeviceType.NvidiaDiscrete;
        if (context.VendorId == 0x1002 || lower.Contains("amd") || lower.Contains("radeon"))
            return isIntegrated ? GpuDeviceType.AmdIntegratedApu : GpuDeviceType.AmdDiscrete;
        if (context.VendorId == 0x8086 || lower.Contains("intel") || lower.Contains("arc"))
            return isIntegrated ? GpuDeviceType.IntelIntegrated : GpuDeviceType.IntelDiscrete;

        return GpuDeviceType.VulkanGeneric;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            if (_freeAction != null && (_devicePointer != IntPtr.Zero || _underlyingResource == null))
            {
                _freeAction(_devicePointer);
                _devicePointer = IntPtr.Zero;
            }
            _underlyingResource?.Dispose();
            _devicePointer = IntPtr.Zero;
            _backendState = null;
            _gpuVirtualAddress = 0;
        }
    }
}
