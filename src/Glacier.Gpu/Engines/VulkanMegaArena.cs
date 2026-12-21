// <copyright file="VulkanMegaArena.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
using Glacier.Gpu.Drivers;

namespace Glacier.Gpu.Engines;

/// <summary>
/// Lightweight sub-allocated handle inside a 2 MiB-aligned <see cref="VulkanMegaArena"/> slab.
/// Zero managed heap allocation on the hot path.
/// </summary>
public readonly unsafe struct VulkanBufferSlice
{
    public IntPtr BufferHandle { get; }
    public IntPtr MemoryHandle { get; }
    public ulong Offset { get; }
    public ulong SizeBytes { get; }
    public ulong DeviceAddress { get; }
    public IntPtr MappedPointer { get; }
    public bool IsHostVisible { get; }
    public bool IsDeviceLocal { get; }

    public bool IsValid => BufferHandle != IntPtr.Zero && SizeBytes > 0;
    public bool HasDeviceAddress => DeviceAddress != 0;
    public bool IsPersistentlyMapped => MappedPointer != IntPtr.Zero;

    internal VulkanBufferSlice(
        IntPtr bufferHandle,
        IntPtr memoryHandle,
        ulong offset,
        ulong sizeBytes,
        ulong deviceAddress,
        IntPtr mappedPointer,
        bool isHostVisible,
        bool isDeviceLocal)
    {
        BufferHandle = bufferHandle;
        MemoryHandle = memoryHandle;
        Offset = offset;
        SizeBytes = sizeBytes;
        DeviceAddress = deviceAddress;
        MappedPointer = mappedPointer;
        IsHostVisible = isHostVisible;
        IsDeviceLocal = isDeviceLocal;
    }

    /// <summary>
    /// Returns a typed host span over the persistently mapped slice when <see cref="IsPersistentlyMapped"/> is true.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Span<T> AsSpan<T>() where T : unmanaged
    {
        if (MappedPointer == IntPtr.Zero)
            throw new InvalidOperationException("Slice is not persistently mapped on host (pure DEVICE_LOCAL discrete VRAM).");

        int maxElements = checked((int)(SizeBytes / (ulong)sizeof(T)));
        return new Span<T>((void*)MappedPointer, maxElements);
    }
}

/// <summary>
/// 2 MiB-aligned Vulkan slab sub-allocator ported from Glacier.Engine <c>VkMegaArena</c>.
/// Eliminates per-buffer <c>vkCreateBuffer</c> / <c>vkAllocateMemory</c> / <c>vkMapMemory</c> / <c>vkDestroyBuffer</c>
/// driver calls and prevents GTT/VRAM page-table fragmentation on RDNA 3.5 UMA and discrete GPUs.
/// </summary>
public sealed unsafe class VulkanMegaArena : IDisposable
{
    /// <summary>2 MiB hugepage alignment matching RDNA 3.5 UMA/GTT and GDDR6 page granularity.</summary>
    public const ulong HugePageAlignment = 2UL * 1024UL * 1024UL;

    /// <summary>Default slab size (64 MiB).</summary>
    public const ulong DefaultSlabBytes = 64UL * 1024UL * 1024UL;

    private struct Slab
    {
        public IntPtr Buffer;
        public IntPtr Memory;
        public IntPtr MappedPtr;
        public ulong DeviceAddress;
        public ulong SizeBytes;
        public ulong Cursor;
        public bool IsHostVisible;
        public bool IsDeviceLocal;
    }

    private readonly VulkanContext _context;
    private readonly Lock _lock = new();
    private readonly List<Slab> _slabs = new();
    private readonly ulong _defaultSlabBytes;
    private readonly bool _preferHostMapped;
    private readonly bool _hostCached;
    private ulong _totalAllocatedBytes;
    private ulong _totalSlabBytes;
    private bool _disposed;

    public VulkanContext Context => _context;
    public ulong DefaultSlabSizeBytes => _defaultSlabBytes;
    public ulong TotalAllocatedBytes { get { lock (_lock) return _totalAllocatedBytes; } }
    public ulong TotalSlabBytes { get { lock (_lock) return _totalSlabBytes; } }
    public int SlabCount { get { lock (_lock) return _slabs.Count; } }
    public bool IsDisposed => _disposed;

    public VulkanMegaArena(
        VulkanContext context,
        ulong defaultSlabBytes = DefaultSlabBytes,
        bool preferHostMapped = true,
        bool hostCached = false)
    {
        _context = context ?? throw new ArgumentNullException(nameof(context));
        ulong minSlab = Math.Max(defaultSlabBytes, HugePageAlignment);
        _defaultSlabBytes = AlignUp(minSlab, HugePageAlignment);
        if (_context.MaxStorageBufferRange > 0 && _defaultSlabBytes > _context.MaxStorageBufferRange)
        {
            ulong capped = _context.MaxStorageBufferRange & ~(HugePageAlignment - 1UL);
            _defaultSlabBytes = Math.Max(HugePageAlignment, capped);
        }
        _preferHostMapped = preferHostMapped;
        _hostCached = hostCached;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static ulong AlignUp(ulong value, ulong alignment) => (value + alignment - 1UL) & ~(alignment - 1UL);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static VulkanBufferSlice CreateSlice(in Slab slab, ulong offset, ulong sizeBytes)
    {
        ulong bda = slab.DeviceAddress != 0 ? slab.DeviceAddress + offset : 0UL;
        IntPtr mapped = slab.MappedPtr != IntPtr.Zero ? (IntPtr)((byte*)slab.MappedPtr + offset) : IntPtr.Zero;
        return new VulkanBufferSlice(
            slab.Buffer,
            slab.Memory,
            offset,
            sizeBytes,
            bda,
            mapped,
            slab.IsHostVisible,
            slab.IsDeviceLocal);
    }

    private void AddSlabLocked(ulong minBytes)
    {
        ulong slabSize = AlignUp(Math.Max(_defaultSlabBytes, minBytes), HugePageAlignment);
        ulong maxRange = _context.MaxStorageBufferRange;
        if (maxRange > 0 && slabSize > maxRange)
        {
            ulong alignedCap = maxRange & ~(HugePageAlignment - 1UL);
            if (minBytes > alignedCap)
                throw new ArgumentOutOfRangeException(nameof(minBytes), $"Requested allocation ({minBytes} B) exceeds device maxStorageBufferRange ({maxRange} B).");
            slabSize = Math.Max(HugePageAlignment, AlignUp(minBytes, HugePageAlignment));
        }

        // If default slab size exceeds available memory on smaller adapters, gracefully step down toward minBytes
        while (true)
        {
            try
            {
                _context.AllocateMegaSlab(
                    slabSize,
                    _preferHostMapped,
                    _hostCached,
                    out IntPtr buf,
                    out IntPtr mem,
                    out IntPtr mapped,
                    out ulong bda,
                    out bool isHostVis,
                    out bool isDevLocal);

                _totalSlabBytes += slabSize;
                _slabs.Add(new Slab
                {
                    Buffer = buf,
                    Memory = mem,
                    MappedPtr = mapped,
                    DeviceAddress = bda,
                    SizeBytes = slabSize,
                    Cursor = 0,
                    IsHostVisible = isHostVis,
                    IsDeviceLocal = isDevLocal
                });
                return;
            }
            catch when (slabSize > AlignUp(Math.Max(minBytes, HugePageAlignment), HugePageAlignment))
            {
                ulong next = AlignUp(slabSize / 2UL, HugePageAlignment);
                ulong floor = AlignUp(Math.Max(minBytes, HugePageAlignment), HugePageAlignment);
                slabSize = Math.Max(next, floor);
            }
        }
    }

    /// <summary>
    /// Sub-allocates <paramref name="bytes"/> aligned to at least 64 bytes (default 256 bytes) for BDA and vectorized loads.
    /// </summary>
    public VulkanBufferSlice AllocateBytes(ulong bytes, ulong alignment = 256)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        ulong reqAlign = Math.Max(alignment, 64UL);
        if ((reqAlign & (reqAlign - 1UL)) != 0)
            throw new ArgumentException("Alignment must be a power of two.", nameof(alignment));
        ulong reqBytes = Math.Max(bytes, 16UL);

        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);

            for (int i = 0; i < _slabs.Count; i++)
            {
                Slab slab = _slabs[i];
                ulong off = AlignUp(slab.Cursor, reqAlign);
                if (off + reqBytes <= slab.SizeBytes)
                {
                    slab.Cursor = off + reqBytes;
                    _slabs[i] = slab;
                    _totalAllocatedBytes += reqBytes;
                    return CreateSlice(in slab, off, reqBytes);
                }
            }

            AddSlabLocked(reqBytes + reqAlign);
            int lastIdx = _slabs.Count - 1;
            Slab newSlab = _slabs[lastIdx];
            ulong newOff = AlignUp(newSlab.Cursor, reqAlign);
            newSlab.Cursor = newOff + reqBytes;
            _slabs[lastIdx] = newSlab;
            _totalAllocatedBytes += reqBytes;
            return CreateSlice(in newSlab, newOff, reqBytes);
        }
    }

    /// <summary>
    /// Sub-allocates storage for <paramref name="elementCount"/> elements of <typeparamref name="T"/>.
    /// </summary>
    public VulkanBufferSlice Allocate<T>(int elementCount, ulong alignment = 256) where T : unmanaged
    {
        if (elementCount < 0)
            throw new ArgumentOutOfRangeException(nameof(elementCount), "Element count must be non-negative.");

        ulong bytes = (ulong)elementCount * (ulong)sizeof(T);
        return AllocateBytes(bytes, alignment);
    }

    /// <summary>
    /// Sub-allocates and populates from host data via direct persistent mapping (zero-copy UMA / host-mapped)
    /// or reusable staging copy (pure <c>DEVICE_LOCAL</c> discrete VRAM).
    /// </summary>
    public VulkanBufferSlice AllocateCopy<T>(ReadOnlySpan<T> srcData, ulong alignment = 256) where T : unmanaged
    {
        ulong bytes = (ulong)srcData.Length * (ulong)sizeof(T);
        VulkanBufferSlice slice = AllocateBytes(bytes, alignment);
        if (bytes > 0)
        {
            Upload(in slice, srcData);
        }
        return slice;
    }

    /// <summary>
    /// Sub-allocates and zero-initializes the region when persistently mapped (or uploads zeros via staging if device-only).
    /// </summary>
    public VulkanBufferSlice AllocateZeroed(ulong bytes, ulong alignment = 256)
    {
        VulkanBufferSlice slice = AllocateBytes(bytes, alignment);
        if (bytes > 0 && slice.MappedPointer != IntPtr.Zero)
        {
            NativeMemory.Clear((void*)slice.MappedPointer, checked((nuint)bytes));
        }
        else if (bytes > 0)
        {
            byte[] zeros = new byte[Math.Min(bytes, 1024UL * 1024UL)];
            ulong remaining = bytes;
            ulong offset = 0;
            fixed (byte* pZeros = zeros)
            {
                while (remaining > 0)
                {
                    ulong chunk = Math.Min(remaining, (ulong)zeros.Length);
                    _context.UploadViaStaging(slice.BufferHandle, (IntPtr)pZeros, chunk, slice.Offset + offset);
                    offset += chunk;
                    remaining -= chunk;
                }
            }
        }
        return slice;
    }

    /// <summary>
    /// Uploads host data into a sub-allocated slice using direct persistent memcpy when mapped, or staging otherwise.
    /// </summary>
    public void Upload<T>(in VulkanBufferSlice slice, ReadOnlySpan<T> srcData, ulong dstOffset = 0) where T : unmanaged
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ulong bytes = (ulong)srcData.Length * (ulong)sizeof(T);
        if (bytes == 0) return;
        if (dstOffset + bytes > slice.SizeBytes)
            throw new ArgumentOutOfRangeException(nameof(srcData), $"Upload range exceeds slice size ({slice.SizeBytes} bytes).");

        fixed (T* pSrc = srcData)
        {
            if (slice.MappedPointer != IntPtr.Zero)
            {
                Buffer.MemoryCopy(pSrc, (byte*)slice.MappedPointer + dstOffset, slice.SizeBytes - dstOffset, bytes);
            }
            else
            {
                _context.UploadViaStaging(slice.BufferHandle, (IntPtr)pSrc, bytes, slice.Offset + dstOffset);
            }
        }
    }

    /// <summary>
    /// Downloads data from a sub-allocated slice into host memory using direct persistent memcpy when mapped, or staging otherwise.
    /// </summary>
    public void Download<T>(in VulkanBufferSlice slice, Span<T> dstData, ulong srcOffset = 0) where T : unmanaged
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ulong bytes = (ulong)dstData.Length * (ulong)sizeof(T);
        if (bytes == 0) return;
        if (srcOffset + bytes > slice.SizeBytes)
            throw new ArgumentOutOfRangeException(nameof(dstData), $"Download range exceeds slice size ({slice.SizeBytes} bytes).");

        fixed (T* pDst = dstData)
        {
            if (slice.MappedPointer != IntPtr.Zero)
            {
                Buffer.MemoryCopy((byte*)slice.MappedPointer + srcOffset, pDst, bytes, bytes);
            }
            else
            {
                _context.DownloadViaStaging((IntPtr)pDst, slice.BufferHandle, bytes, slice.Offset + srcOffset);
            }
        }
    }

    /// <summary>
    /// Resets all slab bump cursors to <c>0</c> without freeing underlying Vulkan memory slabs,
    /// enabling O(1) zero-driver-call reuse across iterations or inference steps.
    /// Caller must ensure no GPU commands referencing prior slices are still in flight.
    /// </summary>
    public void Reset()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        lock (_lock)
        {
            for (int i = 0; i < _slabs.Count; i++)
            {
                Slab slab = _slabs[i];
                slab.Cursor = 0;
                _slabs[i] = slab;
            }
            _totalAllocatedBytes = 0;
        }
    }

    public void Dispose()
    {
        lock (_lock)
        {
            if (_disposed) return;
            _disposed = true;

            if (!_context.IsDisposed && _context.DeviceHandle != IntPtr.Zero)
            {
                _context.Synchronize();
                foreach (var slab in _slabs)
                {
                    _context.DestroyMappedBuffer(slab.Buffer, slab.Memory, slab.MappedPtr);
                }
            }

            _slabs.Clear();
            _totalAllocatedBytes = 0;
            _totalSlabBytes = 0;
        }
        GC.SuppressFinalize(this);
    }
}
