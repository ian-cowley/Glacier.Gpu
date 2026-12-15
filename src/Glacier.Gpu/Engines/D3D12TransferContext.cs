// <copyright file="D3D12TransferContext.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Gpu.Engines;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.Versioning;
using System.Threading;
using Vortice.Direct3D12;

/// <summary>
/// Thread-safe Direct3D 12 compute-queue transfer context for <see cref="Common.GpuBuffer{T}"/>
/// host-to-device, device-to-host, and device-to-device DMA copies on Windows.
/// Isolated behind <see cref="SupportedOSPlatformAttribute"/> and <see cref="MethodImplOptions.NoInlining"/>
/// so Linux/macOS hosts never JIT Vortice D3D12 types.
/// </summary>
[SupportedOSPlatform("windows")]
internal sealed unsafe class D3D12TransferContext : IDisposable
{
    private static readonly ConditionalWeakTable<ID3D12Device, D3D12TransferContext> s_deviceContexts = new();

    private readonly Lock _lock = new();
    private readonly ID3D12Device _device;
    private ID3D12CommandQueue? _queue;
    private ID3D12CommandAllocator? _cmdAlloc;
    private ID3D12GraphicsCommandList? _cmdList;
    private ID3D12Fence? _fence;
    private ulong _fenceValue;
    private AutoResetEvent? _fenceEvent;
    private bool _disposed;

    public ID3D12Device Device => _device;

    private D3D12TransferContext(ID3D12Device device)
    {
        _device = device ?? throw new ArgumentNullException(nameof(device));
        _queue = _device.CreateCommandQueue(new CommandQueueDescription(CommandListType.Compute));
        _cmdAlloc = _device.CreateCommandAllocator(CommandListType.Compute);
        _cmdList = _device.CreateCommandList<ID3D12GraphicsCommandList>(0, CommandListType.Compute, _cmdAlloc);
        _cmdList.Close();
        _fence = _device.CreateFence(0);
        _fenceValue = 0;
        _fenceEvent = new AutoResetEvent(false);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    public static D3D12TransferContext GetOrCreate(ID3D12Device device)
    {
        ArgumentNullException.ThrowIfNull(device);
        return s_deviceContexts.GetValue(device, static dev => new D3D12TransferContext(dev));
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    public void Upload(ID3D12Resource destination, IntPtr srcHost, ulong bytes, ulong dstOffset = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(destination);
        if (bytes == 0) return;

        lock (_lock)
        {
            EnsureOpen();
            using var upload = _device.CreateCommittedResource(
                new HeapProperties(HeapType.Upload),
                HeapFlags.None,
                ResourceDescription.Buffer(bytes),
                ResourceStates.GenericRead);

            void* pMapped = null;
            upload.Map(0, null, &pMapped);
            Buffer.MemoryCopy((void*)srcHost, pMapped, bytes, bytes);
            upload.Unmap(0);

            _cmdAlloc!.Reset();
            _cmdList!.Reset(_cmdAlloc, null);
            _cmdList.CopyBufferRegion(destination, dstOffset, upload, 0, bytes);
            _cmdList.Close();

            _queue!.ExecuteCommandList(_cmdList);
            SynchronizeLocked();
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    public void Download(IntPtr dstHost, ID3D12Resource source, ulong bytes, ulong srcOffset = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(source);
        if (bytes == 0) return;

        lock (_lock)
        {
            EnsureOpen();
            using var readback = _device.CreateCommittedResource(
                new HeapProperties(HeapType.Readback),
                HeapFlags.None,
                ResourceDescription.Buffer(bytes),
                ResourceStates.CopyDest);

            _cmdAlloc!.Reset();
            _cmdList!.Reset(_cmdAlloc, null);
            _cmdList.ResourceBarrierTransition(source, ResourceStates.Common, ResourceStates.CopySource);
            _cmdList.CopyBufferRegion(readback, 0, source, srcOffset, bytes);
            _cmdList.ResourceBarrierTransition(source, ResourceStates.CopySource, ResourceStates.Common);
            _cmdList.Close();

            _queue!.ExecuteCommandList(_cmdList);
            SynchronizeLocked();

            void* pRead = null;
            readback.Map(0, null, &pRead);
            Buffer.MemoryCopy(pRead, (void*)dstHost, bytes, bytes);
            readback.Unmap(0);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    public void CopyDeviceToDevice(
        ID3D12Resource destination,
        ID3D12Resource source,
        ulong bytes,
        ulong dstOffset = 0,
        ulong srcOffset = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(destination);
        ArgumentNullException.ThrowIfNull(source);
        if (bytes == 0) return;

        lock (_lock)
        {
            EnsureOpen();
            if (ReferenceEquals(destination, source) || destination.NativePointer == source.NativePointer)
            {
                // D3D12 does not allow a single resource to be simultaneously CopySource and CopyDest.
                using var scratch = _device.CreateCommittedResource(
                    new HeapProperties(HeapType.Default),
                    HeapFlags.None,
                    ResourceDescription.Buffer(bytes),
                    ResourceStates.Common);

                _cmdAlloc!.Reset();
                _cmdList!.Reset(_cmdAlloc, null);
                _cmdList.ResourceBarrierTransition(source, ResourceStates.Common, ResourceStates.CopySource);
                _cmdList.CopyBufferRegion(scratch, 0, source, srcOffset, bytes);
                _cmdList.ResourceBarrierTransition(source, ResourceStates.CopySource, ResourceStates.CopyDest);
                _cmdList.ResourceBarrierTransition(scratch, ResourceStates.CopyDest, ResourceStates.CopySource);
                _cmdList.CopyBufferRegion(destination, dstOffset, scratch, 0, bytes);
                _cmdList.ResourceBarrierTransition(destination, ResourceStates.CopyDest, ResourceStates.Common);
                _cmdList.Close();

                _queue!.ExecuteCommandList(_cmdList);
                SynchronizeLocked();
                return;
            }

            _cmdAlloc!.Reset();
            _cmdList!.Reset(_cmdAlloc, null);
            _cmdList.ResourceBarrierTransition(source, ResourceStates.Common, ResourceStates.CopySource);
            _cmdList.CopyBufferRegion(destination, dstOffset, source, srcOffset, bytes);
            _cmdList.ResourceBarrierTransition(source, ResourceStates.CopySource, ResourceStates.Common);
            _cmdList.ResourceBarrierTransition(destination, ResourceStates.CopyDest, ResourceStates.Common);
            _cmdList.Close();

            _queue!.ExecuteCommandList(_cmdList);
            SynchronizeLocked();
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    public void Synchronize()
    {
        if (_disposed) return;
        lock (_lock)
        {
            if (_disposed) return;
            SynchronizeLocked();
        }
    }

    private void EnsureOpen()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_queue == null || _cmdAlloc == null || _cmdList == null || _fence == null || _fenceEvent == null)
            throw new InvalidOperationException("D3D12 transfer context is not initialized.");
    }

    private void SynchronizeLocked()
    {
        if (_queue == null || _fence == null || _fenceEvent == null) return;

        _fenceValue++;
        _queue.Signal(_fence, _fenceValue);

        if (_fence.CompletedValue < _fenceValue)
        {
            for (int s = 0; s < 64 && _fence.CompletedValue < _fenceValue; s++)
            {
                Thread.SpinWait(8);
            }

            if (_fence.CompletedValue < _fenceValue)
            {
                _fence.SetEventOnCompletion(_fenceValue, _fenceEvent);
                _fenceEvent.WaitOne();
            }
        }
    }

    public void Dispose()
    {
        lock (_lock)
        {
            if (_disposed) return;
            _disposed = true;
            try { SynchronizeLocked(); } catch { }

            _fenceEvent?.Dispose();
            _fenceEvent = null;
            _fence?.Dispose();
            _fence = null;
            _cmdList?.Dispose();
            _cmdList = null;
            _cmdAlloc?.Dispose();
            _cmdAlloc = null;
            _queue?.Dispose();
            _queue = null;
        }
        GC.SuppressFinalize(this);
    }

    ~D3D12TransferContext()
    {
        if (!Environment.HasShutdownStarted)
        {
            Dispose();
        }
    }
}
