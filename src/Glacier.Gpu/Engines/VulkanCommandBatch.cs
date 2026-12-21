// <copyright file="VulkanCommandBatch.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

using System;
using System.Diagnostics;
using System.Threading;
using Glacier.Gpu.Drivers;

namespace Glacier.Gpu.Engines;

/// <summary>
/// Reusable Vulkan command-buffer &amp; fence batch recorder ported from Glacier.Engine <c>VkRuntime</c>.
/// Records multiple BDA push-constant compute dispatches, compute-to-compute memory barriers,
/// and indirect dispatches into a single <c>vkQueueSubmit</c> with zero per-dispatch heap allocations.
/// </summary>
public sealed unsafe class VulkanCommandBatch : IDisposable
{
    private readonly VulkanContext _context;
    private readonly Lock _lock = new();
    private IntPtr _commandBuffer;
    private IntPtr _fence;
    private bool _recording;
    private bool _disposed;

    public IntPtr CommandBufferHandle => _commandBuffer;
    public IntPtr FenceHandle => _fence;
    public bool IsRecording => _recording;
    public bool IsDisposed => _disposed;

    public VulkanCommandBatch(VulkanContext context)
    {
        _context = context ?? throw new ArgumentNullException(nameof(context));
        IntPtr device = _context.DeviceHandle;
        _commandBuffer = _context.AllocateCommandBuffer();

        var fenceInfo = new VulkanDriver.VkFenceCreateInfo
        {
            sType = VulkanDriver.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            flags = 0
        };
        VulkanDriver.Check(VulkanDriver.CreateFence(device, ref fenceInfo, IntPtr.Zero, out _fence), "vkCreateFence(batch)");
    }

    public void Begin(bool oneTimeSubmit = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        lock (_lock)
        {
            if (_recording)
                throw new InvalidOperationException("VulkanCommandBatch is already recording.");

            VulkanDriver.Check(VulkanDriver.ResetCommandBuffer(_commandBuffer, 0), "vkResetCommandBuffer(batch)");
            var beginInfo = new VulkanDriver.VkCommandBufferBeginInfo
            {
                sType = VulkanDriver.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                flags = oneTimeSubmit ? VulkanDriver.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT : 0u
            };
            VulkanDriver.Check(VulkanDriver.BeginCommandBuffer(_commandBuffer, ref beginInfo), "vkBeginCommandBuffer(batch)");
            _recording = true;
        }
    }

    public void DispatchBda<TPush>(
        VulkanComputePipeline pipeline,
        in TPush pushConstants,
        uint groupCountX,
        uint groupCountY = 1,
        uint groupCountZ = 1) where TPush : unmanaged
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(pipeline);
        ObjectDisposedException.ThrowIf(pipeline.IsDisposed, pipeline);
        if (!pipeline.UsesBufferDeviceAddress)
            throw new ArgumentException("Pipeline was not created as a zero-descriptor-set BDA pipeline.", nameof(pipeline));
        if ((uint)sizeof(TPush) != pipeline.PushConstantBytes)
            throw new ArgumentException($"Expected {pipeline.PushConstantBytes} push constant bytes, received {sizeof(TPush)}.", nameof(pushConstants));
        if (groupCountX == 0 || groupCountY == 0 || groupCountZ == 0)
            throw new ArgumentOutOfRangeException(nameof(groupCountX), "Dispatch workgroup dimensions must be >= 1.");

        lock (_lock)
        {
            EnsureRecording();
            VulkanDriver.CmdBindPipeline(_commandBuffer, VulkanDriver.VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.PipelineHandle);
            fixed (TPush* pPush = &pushConstants)
            {
                VulkanDriver.CmdPushConstants(
                    _commandBuffer,
                    pipeline.PipelineLayoutHandle,
                    VulkanDriver.VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    (uint)sizeof(TPush),
                    (IntPtr)pPush);
            }
            VulkanDriver.CmdDispatch(_commandBuffer, groupCountX, groupCountY, groupCountZ);
        }
    }

    public void DispatchBdaIndirect<TPush>(
        VulkanComputePipeline pipeline,
        in TPush pushConstants,
        IntPtr indirectBuffer,
        ulong indirectOffset = 0) where TPush : unmanaged
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(pipeline);
        ObjectDisposedException.ThrowIf(pipeline.IsDisposed, pipeline);
        if (!pipeline.UsesBufferDeviceAddress)
            throw new ArgumentException("Pipeline was not created as a zero-descriptor-set BDA pipeline.", nameof(pipeline));
        if ((uint)sizeof(TPush) != pipeline.PushConstantBytes)
            throw new ArgumentException($"Expected {pipeline.PushConstantBytes} push constant bytes, received {sizeof(TPush)}.", nameof(pushConstants));
        if (indirectBuffer == IntPtr.Zero)
            throw new ArgumentException("Indirect buffer handle cannot be zero.", nameof(indirectBuffer));

        lock (_lock)
        {
            EnsureRecording();
            VulkanDriver.CmdBindPipeline(_commandBuffer, VulkanDriver.VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.PipelineHandle);
            fixed (TPush* pPush = &pushConstants)
            {
                VulkanDriver.CmdPushConstants(
                    _commandBuffer,
                    pipeline.PipelineLayoutHandle,
                    VulkanDriver.VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    (uint)sizeof(TPush),
                    (IntPtr)pPush);
            }
            VulkanDriver.CmdDispatchIndirect(_commandBuffer, indirectBuffer, indirectOffset);
        }
    }

    public void BarrierCompute()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        lock (_lock)
        {
            EnsureRecording();
            var barrier = new VulkanDriver.VkMemoryBarrier
            {
                sType = VulkanDriver.VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                srcAccessMask = VulkanDriver.VK_ACCESS_SHADER_WRITE_BIT,
                dstAccessMask = VulkanDriver.VK_ACCESS_SHADER_READ_BIT |
                                VulkanDriver.VK_ACCESS_SHADER_WRITE_BIT |
                                VulkanDriver.VK_ACCESS_INDIRECT_COMMAND_READ_BIT
            };
            VulkanDriver.CmdPipelineBarrier(
                _commandBuffer,
                VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VulkanDriver.VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                0,
                1,
                &barrier,
                0,
                IntPtr.Zero,
                0,
                IntPtr.Zero);
        }
    }

    public void BarrierHostRead()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        lock (_lock)
        {
            EnsureRecording();
            var barrier = new VulkanDriver.VkMemoryBarrier
            {
                sType = VulkanDriver.VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                srcAccessMask = VulkanDriver.VK_ACCESS_SHADER_WRITE_BIT | VulkanDriver.VK_ACCESS_TRANSFER_WRITE_BIT,
                dstAccessMask = VulkanDriver.VK_ACCESS_HOST_READ_BIT |
                                VulkanDriver.VK_ACCESS_SHADER_READ_BIT |
                                VulkanDriver.VK_ACCESS_SHADER_WRITE_BIT
            };
            VulkanDriver.CmdPipelineBarrier(
                _commandBuffer,
                VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VulkanDriver.VK_PIPELINE_STAGE_TRANSFER_BIT,
                VulkanDriver.VK_PIPELINE_STAGE_HOST_BIT | VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &barrier,
                0,
                IntPtr.Zero,
                0,
                IntPtr.Zero);
        }
    }

    public void BarrierTransferToCompute()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        lock (_lock)
        {
            EnsureRecording();
            var barrier = new VulkanDriver.VkMemoryBarrier
            {
                sType = VulkanDriver.VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                srcAccessMask = VulkanDriver.VK_ACCESS_HOST_WRITE_BIT | VulkanDriver.VK_ACCESS_TRANSFER_WRITE_BIT,
                dstAccessMask = VulkanDriver.VK_ACCESS_SHADER_READ_BIT |
                                VulkanDriver.VK_ACCESS_SHADER_WRITE_BIT |
                                VulkanDriver.VK_ACCESS_INDIRECT_COMMAND_READ_BIT
            };
            VulkanDriver.CmdPipelineBarrier(
                _commandBuffer,
                VulkanDriver.VK_PIPELINE_STAGE_HOST_BIT | VulkanDriver.VK_PIPELINE_STAGE_TRANSFER_BIT,
                VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VulkanDriver.VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                0,
                1,
                &barrier,
                0,
                IntPtr.Zero,
                0,
                IntPtr.Zero);
        }
    }

    public void End()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        lock (_lock)
        {
            EnsureRecording();
            VulkanDriver.Check(VulkanDriver.EndCommandBuffer(_commandBuffer), "vkEndCommandBuffer(batch)");
            _recording = false;
        }
    }

    public double SubmitAndWait()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        lock (_lock)
        {
            if (_recording)
            {
                VulkanDriver.Check(VulkanDriver.EndCommandBuffer(_commandBuffer), "vkEndCommandBuffer(batch)");
                _recording = false;
            }

            long t0 = Stopwatch.GetTimestamp();
            _context.SubmitCommandBufferWithFence(_commandBuffer, _fence, "batch");
            return Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
        }
    }

    private void EnsureRecording()
    {
        if (!_recording)
            throw new InvalidOperationException("VulkanCommandBatch is not recording. Call Begin() first.");
    }

    public void Dispose()
    {
        lock (_lock)
        {
            if (_disposed) return;
            _disposed = true;
            _recording = false;

            IntPtr device = _context.DeviceHandle;
            if (device != IntPtr.Zero && !_context.IsDisposed)
            {
                _context.Synchronize();
                if (_commandBuffer != IntPtr.Zero)
                {
                    _context.FreeCommandBuffer(_commandBuffer);
                    _commandBuffer = IntPtr.Zero;
                }
                if (_fence != IntPtr.Zero)
                {
                    VulkanDriver.DestroyFence(device, _fence, IntPtr.Zero);
                    _fence = IntPtr.Zero;
                }
            }
            _commandBuffer = IntPtr.Zero;
        }
        GC.SuppressFinalize(this);
    }
}
