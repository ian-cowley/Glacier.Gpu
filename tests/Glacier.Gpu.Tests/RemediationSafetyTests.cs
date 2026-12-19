using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Gpu.Common;
using Glacier.Gpu.Compilation;
using Glacier.Gpu.Engines;
using Glacier.Gpu.RingBuffer;
using Xunit;

namespace Glacier.Gpu.Tests;

public sealed unsafe class RemediationSafetyTests
{
    [Theory]
    [InlineData("sm_75", true)]
    [InlineData("sm_89", true)]
    [InlineData("sm_90a", true)]
    [InlineData("sm_120f", true)]
    [InlineData("sm_89 --output-file=evil", false)]
    [InlineData("sm_89;whoami", false)]
    [InlineData("../sm_89", false)]
    [InlineData("SM_89", false)]
    [InlineData("", false)]
    public void KernelCompiler_ValidatesTargetArch(string arch, bool expectedValid)
    {
        Assert.Equal(expectedValid, KernelCompiler.IsValidTargetArch(arch));
        if (!expectedValid)
        {
            Assert.Throws<ArgumentException>(() => KernelCompiler.CompileOrPreparePtx(".version 7.5\n.target sm_75\n", arch));
        }
    }

    [Fact]
    public void KernelCompiler_NormalizePtxDirectives_HandlesSm90aAndLineAnchoring()
    {
        string ptx = "// comment mentioning .version 1.0\n.version 7.5\n.target sm_75\n";
        string normalized = KernelCompiler.NormalizePtxDirectives(ptx, "sm_90a");
        Assert.Contains("// comment mentioning .version 1.0", normalized);
        Assert.Contains("\n.version 8.0\n", normalized);
        Assert.Contains("\n.target sm_90a\n", normalized);
    }

    [Fact]
    public void UnifiedMemoryBlock_PreventsOverflowAndDoubleDispose()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new UnifiedMemoryBlock<float>(IntPtr.Zero, IntPtr.Zero, -1));

        // 536_870_912 floats * 4 bytes = 2_147_483_648 (previously overflowed signed 32-bit int and sign-extended to ~18 EB).
        var huge = new UnifiedMemoryBlock<float>(IntPtr.Zero, IntPtr.Zero, 536_870_912);
        Assert.Equal((nuint)2_147_483_648UL, huge.SizeInBytes);
        Assert.Throws<InvalidOperationException>(() => _ = huge.Span);
        huge.Dispose();
        Assert.True(huge.IsDisposed);
        Assert.Equal(IntPtr.Zero, huge.HostPointer);
        Assert.Equal(IntPtr.Zero, huge.DevicePointer);

        int freeCount = 0;
        IntPtr mem = Marshal.AllocHGlobal(64);
        var block = new UnifiedMemoryBlock<float>(mem, mem, 16, ptr =>
        {
            Interlocked.Increment(ref freeCount);
            Marshal.FreeHGlobal(ptr);
        });

        Parallel.For(0, 16, _ => block.Dispose());
        Assert.Equal(1, freeCount);
        Assert.True(block.IsDisposed);
        Assert.Equal(IntPtr.Zero, block.HostPointer);
        Assert.Throws<ObjectDisposedException>(() => _ = block.Span);
        Assert.Throws<ObjectDisposedException>(() => _ = block.ReadOnlySpan);
        Assert.Throws<ObjectDisposedException>(() => _ = block.ItemRef(0));
    }

    [Fact]
    public void PersistentRingBuffer_SaturatedShutdownDoesNotOverwriteActiveSlot_AndDisposeIsAtomic()
    {
        const int capacity = 4;
        int bytes = sizeof(GpuWorkTask) * capacity;
        IntPtr mem = Marshal.AllocHGlobal(bytes);
        int disposeCount = 0;
        try
        {
            using var ring = new PersistentRingBuffer(
                mem,
                mem,
                capacity,
                shutdownAction: static () => { },
                disposeAction: () => Interlocked.Increment(ref disposeCount));

            var snapshotIds = new uint[capacity];
            var snapshotOps = new uint[capacity];
            GpuWorkTask* tasks = (GpuWorkTask*)mem;
            for (int i = 0; i < capacity; i++)
            {
                snapshotIds[i] = ring.Enqueue(TaskOpCode.VectorAdd, (uint)(i + 1), 1, 2, 3);
                snapshotOps[i] = tasks[i].OpCode;
            }

            // Ring is completely saturated; Shutdown must not overwrite any active slot.
            ring.Shutdown();
            for (int i = 0; i < capacity; i++)
            {
                Assert.Equal(snapshotIds[i], tasks[i].TaskId);
                Assert.Equal(snapshotOps[i], tasks[i].OpCode);
                Assert.Equal(0u, tasks[i].Status);
            }

            Parallel.For(0, 16, _ => ring.Dispose());
            Assert.Equal(1, disposeCount);
            Assert.True(ring.IsDisposed);
        }
        finally
        {
            Marshal.FreeHGlobal(mem);
        }
    }

    [Fact]
    public void PersistentRingBuffer_DirectDisposeWithoutShutdown_EnqueuesShutdownCommand()
    {
        const int capacity = 4;
        int bytes = sizeof(GpuWorkTask) * capacity;
        IntPtr mem = Marshal.AllocHGlobal(bytes);
        int shutdownActionCalled = 0;
        int disposeActionCalled = 0;
        try
        {
            var ring = new PersistentRingBuffer(
                mem,
                mem,
                capacity,
                shutdownAction: () => Interlocked.Increment(ref shutdownActionCalled),
                disposeAction: () => Interlocked.Increment(ref disposeActionCalled));

            ring.Dispose();

            GpuWorkTask* tasks = (GpuWorkTask*)mem;
            Assert.Equal((uint)TaskOpCode.Shutdown, tasks[0].OpCode);
            Assert.Equal(1u, tasks[0].TaskId);
            Assert.Equal(1, shutdownActionCalled);
            Assert.Equal(1, disposeActionCalled);
            Assert.True(ring.IsDisposed);
        }
        finally
        {
            Marshal.FreeHGlobal(mem);
        }
    }

    [Fact]
    public void DirectMlGraphDelegate_RejectsNonFloat32InManagedFallback()
    {
        var graph = new DirectMlGraphDefinition(
            new Dictionary<string, DirectMlTensorDesc>(StringComparer.Ordinal)
            {
                ["x"] = new("x", [2], DirectMlDataType.Float16),
                ["y"] = new("y", [2], DirectMlDataType.Float16)
            },
            ["x"],
            ["y"],
            [
                new DirectMlGraphNode("relu0", DirectMlOpType.ActivationRelu, ["x"], "y")
            ]);

        using var dml = new DirectMlGraphDelegate(allowSoftwareFallback: true, overrideDirectMlAvailable: false);
        using var compiled = dml.Compile(graph);
        Assert.Throws<NotSupportedException>(() => compiled.Execute(new Dictionary<string, float[]> { ["x"] = [1f, -1f] }));
    }
}
