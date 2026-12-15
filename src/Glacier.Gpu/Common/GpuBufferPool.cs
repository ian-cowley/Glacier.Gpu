// <copyright file="GpuBufferPool.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Gpu.Common;

using System;
using System.Collections.Generic;
using System.Numerics;
using System.Threading;

/// <summary>
/// Thread-safe power-of-two bucket pool of <see cref="GpuBuffer{T}"/> instances backed by an <see cref="IGpuEngine"/>.
/// Reduces per-step VRAM allocation overhead for Wave 2 autograd workspaces and vector search batches.
/// </summary>
/// <typeparam name="T">Unmanaged element type.</typeparam>
public sealed class GpuBufferPool<T> : IDisposable where T : unmanaged
{
    private const int MinBucketElements = 64;
    private const int MaxBuffersPerBucket = 8;

    private readonly IGpuEngine _engine;
    private readonly Lock _lock = new();
    private readonly Dictionary<int, Stack<GpuBuffer<T>>> _buckets = new();
    private int _rentedCount;
    private int _pooledCount;
    private bool _disposed;

    /// <summary>Gets the backing compute engine.</summary>
    public IGpuEngine Engine => _engine;

    /// <summary>Gets the number of buffers currently pooled and idle.</summary>
    public int PooledCount { get { lock (_lock) return _pooledCount; } }

    /// <summary>Gets the number of active buffers currently rented out.</summary>
    public int ActiveRentedCount => Volatile.Read(ref _rentedCount);

    /// <summary>Gets a value indicating whether this pool has been disposed.</summary>
    public bool IsDisposed => Volatile.Read(ref _disposed);

    public GpuBufferPool(IGpuEngine engine)
    {
        _engine = engine ?? throw new ArgumentNullException(nameof(engine));
        if (!engine.IsInitialized)
            throw new InvalidOperationException("Engine must be initialized before creating a GpuBufferPool.");
    }

    /// <summary>
    /// Rents a <see cref="GpuBuffer{T}"/> with at least <paramref name="minElements"/> capacity.
    /// </summary>
    public GpuBuffer<T> Rent(int minElements)
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        if (minElements < 0)
            throw new ArgumentOutOfRangeException(nameof(minElements), "Minimum element count must be non-negative.");

        int bucketCapacity = ComputeBucketSize(minElements);
        GpuBuffer<T>? recycled = null;

        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_buckets.TryGetValue(bucketCapacity, out Stack<GpuBuffer<T>>? stack) && stack.Count > 0)
            {
                recycled = stack.Pop();
                _pooledCount--;
            }
        }

        if (recycled != null && !recycled.IsDisposed)
        {
            Interlocked.Increment(ref _rentedCount);
            return recycled;
        }

        GpuBuffer<T> created = GpuBuffer<T>.Allocate(_engine, bucketCapacity);
        Interlocked.Increment(ref _rentedCount);
        return created;
    }

    /// <summary>
    /// Returns a buffer rented from this pool for reuse, or disposes it if the pool is full or disposed.
    /// </summary>
    public void Return(GpuBuffer<T>? buffer)
    {
        if (buffer is null) return;

        Interlocked.Decrement(ref _rentedCount);

        if (buffer.IsDisposed)
            return;

        int capacity = buffer.ElementCount;
        bool shouldStore = false;

        lock (_lock)
        {
            if (!_disposed && capacity >= MinBucketElements && BitOperations.IsPow2((uint)capacity))
            {
                if (!_buckets.TryGetValue(capacity, out Stack<GpuBuffer<T>>? stack))
                {
                    stack = new Stack<GpuBuffer<T>>(MaxBuffersPerBucket);
                    _buckets[capacity] = stack;
                }

                if (stack.Count < MaxBuffersPerBucket)
                {
                    stack.Push(buffer);
                    _pooledCount++;
                    shouldStore = true;
                }
            }
        }

        if (!shouldStore)
        {
            buffer.Dispose();
        }
    }

    /// <summary>
    /// Disposes all idle buffers currently held in the pool.
    /// </summary>
    public void Trim()
    {
        List<GpuBuffer<T>> toDispose;
        lock (_lock)
        {
            if (_pooledCount == 0) return;
            toDispose = new List<GpuBuffer<T>>(_pooledCount);
            foreach (var stack in _buckets.Values)
            {
                while (stack.Count > 0)
                {
                    toDispose.Add(stack.Pop());
                }
            }
            _buckets.Clear();
            _pooledCount = 0;
        }

        foreach (var buf in toDispose)
        {
            buf.Dispose();
        }
    }

    private static int ComputeBucketSize(int minElements)
    {
        int clamped = Math.Max(MinBucketElements, minElements);
        uint pow2 = BitOperations.RoundUpToPowerOf2((uint)clamped);
        return checked((int)pow2);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        List<GpuBuffer<T>> toDispose;
        lock (_lock)
        {
            if (_disposed) return;
            _disposed = true;
            toDispose = new List<GpuBuffer<T>>(_pooledCount);
            foreach (var stack in _buckets.Values)
            {
                while (stack.Count > 0)
                {
                    toDispose.Add(stack.Pop());
                }
            }
            _buckets.Clear();
            _pooledCount = 0;
        }

        foreach (var buf in toDispose)
        {
            buf.Dispose();
        }
    }
}
