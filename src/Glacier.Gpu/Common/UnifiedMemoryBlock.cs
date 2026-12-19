using System;
using System.Runtime.CompilerServices;
using System.Threading;

namespace Glacier.Gpu.Common;

/// <summary>
/// Contiguous unmanaged memory block mapped simultaneously into CPU and GPU address spaces.
/// Enables true zero-copy data exchange with zero PCIe staging copies.
/// </summary>
public sealed unsafe class UnifiedMemoryBlock<T> : IDisposable where T : unmanaged
{
    private IntPtr _hostPtr;
    private IntPtr _devPtr;
    private readonly nuint _sizeInBytes;
    private readonly int _elementCount;
    private readonly Action<IntPtr>? _freeAction;
    private int _disposed;

    public IntPtr HostPointer => _hostPtr;
    public IntPtr DevicePointer => _devPtr;
    public nuint SizeInBytes => _sizeInBytes;
    public int Length => _elementCount;
    public bool IsDisposed => Volatile.Read(ref _disposed) != 0;

    public Span<T> Span
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (_elementCount > 0 && _hostPtr == IntPtr.Zero)
                throw new InvalidOperationException("UnifiedMemoryBlock host pointer is null.");
            return new Span<T>((void*)_hostPtr, _elementCount);
        }
    }

    public ReadOnlySpan<T> ReadOnlySpan
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (_elementCount > 0 && _hostPtr == IntPtr.Zero)
                throw new InvalidOperationException("UnifiedMemoryBlock host pointer is null.");
            return new ReadOnlySpan<T>((void*)_hostPtr, _elementCount);
        }
    }

    public UnifiedMemoryBlock(IntPtr hostPtr, IntPtr devPtr, int elementCount, Action<IntPtr>? freeAction = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(elementCount);
        _sizeInBytes = checked((nuint)((ulong)elementCount * (ulong)sizeof(T)));
        _hostPtr = hostPtr;
        _devPtr = devPtr;
        _elementCount = elementCount;
        _freeAction = freeAction;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ref T ItemRef(int index)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if ((uint)index >= (uint)_elementCount)
            throw new ArgumentOutOfRangeException(nameof(index));
        if (_hostPtr == IntPtr.Zero)
            throw new InvalidOperationException("UnifiedMemoryBlock host pointer is null.");

        return ref ((T*)_hostPtr)[index];
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            IntPtr hostPtr = _hostPtr;
            _hostPtr = IntPtr.Zero;
            _devPtr = IntPtr.Zero;
            if (hostPtr != IntPtr.Zero && _freeAction != null)
            {
                _freeAction(hostPtr);
            }
        }
    }
}
