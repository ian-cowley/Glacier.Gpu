using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using Glacier.Gpu.Common;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;
using Glacier.Gpu.Factory;
using Xunit;

namespace Glacier.Gpu.Tests;

public unsafe class MetalBackendTests
{
    [Fact]
    public void MetalDriver_PlatformGuards_ReturnSafeDefaultsOnNonAppleHosts()
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            return;

        Assert.False(MetalDriver.IsAvailable());
        Assert.False(GpuEngineFactory.HasMetal);
        Assert.Equal(0, MetalDriver.GetDeviceCount());
        Assert.Null(GpuEngineFactory.TryCreateMetalEngine());
        Assert.Throws<PlatformNotSupportedException>(() => MetalDriver.CreateDevice());
    }

    [Theory]
    [InlineData("Apple M1", MTLGPUFamily.Apple7, "Apple M1", 8, false, false)]
    [InlineData("Apple M1 Max", MTLGPUFamily.Apple7, "Apple M1", 32, false, false)]
    [InlineData("Apple M2 Pro", MTLGPUFamily.Apple8, "Apple M2", 19, true, false)]
    [InlineData("Apple M3 Max", MTLGPUFamily.Apple9, "Apple M3", 40, true, true)]
    [InlineData("Apple M4 Ultra", MTLGPUFamily.Apple9, "Apple M4", 80, true, true)]
    [InlineData("Apple M5 Pro", MTLGPUFamily.Apple10, "Apple M5", 20, true, true)]
    [InlineData("Apple M6 Max", MTLGPUFamily.Apple10, "Apple M6", 40, true, true)]
    [InlineData("Apple A18 Pro", MTLGPUFamily.Apple9, "Apple A18", 6, true, true)]
    public void MetalDriver_ResolveAppleGpuFamily_DetectsM1ThroughM6AndA18(
        string deviceName,
        MTLGPUFamily expectedFamily,
        string expectedGen,
        int expectedCores,
        bool expectedBf16,
        bool expectedRayTracing)
    {
        var info = MetalDriver.ResolveAppleGpuFamily(deviceName, fam => fam <= expectedFamily);
        Assert.Equal(expectedGen, info.Generation);
        Assert.Equal(expectedFamily, info.MetalGpuFamily);
        Assert.Equal(expectedCores, info.EstimatedGpuCores);
        Assert.Equal(expectedBf16, info.SupportsBfloat16);
        Assert.Equal(expectedRayTracing, info.SupportsRayTracing);
    }

    [Fact]
    public void MetalComputeEngine_FullLifecycleAndKernels_ExecuteOnMockRuntime()
    {
        using var mock = new MockMetalRuntime("Apple M4 Max", MTLGPUFamily.Apple9);
        using var engine = new MetalComputeEngine(mock, deviceIndex: 0);

        engine.Initialize();
        Assert.True(engine.IsInitialized);
        Assert.Equal(GpuDeviceType.AppleSiliconMetal, engine.DeviceInfo.DeviceType);
        Assert.True(engine.DeviceInfo.IsUnifiedMemory);
        Assert.Equal("Apple M4", engine.FamilyInfo.Generation);
        Assert.Equal(40, engine.FamilyInfo.EstimatedGpuCores);

        // Shared buffer allocation + GpuBuffer CopyFromHost/CopyToHost/CopyFromDevice
        const int n = 8;
        using var bufA = engine.AllocateSharedBuffer<float>(n);
        using var bufB = engine.AllocateSharedBuffer<float>(n);
        using var bufC = engine.AllocateSharedBuffer<float>(n);
        using var bufCopy = engine.AllocateSharedBuffer<float>(n);

        float[] hostA = [1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f];
        float[] hostB = [10f, 20f, 30f, 40f, 50f, 60f, 70f, 80f];
        bufA.CopyFromHost(hostA);
        bufB.CopyFromHost(hostB);
        bufCopy.CopyFromDevice(bufA);

        float[] roundtrip = new float[n];
        bufCopy.CopyToHost(roundtrip);
        Assert.Equal(hostA, roundtrip);

        // UnifiedMemoryBlock zero-copy span access
        using var uma = engine.AllocateUnifiedMemory<float>(4);
        uma.Span[0] = 42.5f;
        Assert.Equal(42.5f, uma.ReadOnlySpan[0]);

        // Pipeline caching
        var p1 = engine.CompilePipeline(MetalKernelSources.VectorAddMsl, "vector_add");
        var p2 = engine.CompilePipeline(MetalKernelSources.VectorAddMsl, "vector_add");
        Assert.Same(p1, p2);

        // VectorAdd dispatch
        engine.DispatchVectorAdd(bufA, bufB, bufC, n);
        float[] vecOut = new float[n];
        bufC.CopyToHost(vecOut);
        for (int i = 0; i < n; i++)
            Assert.Equal(hostA[i] + hostB[i], vecOut[i], precision: 5);

        // GEMM dispatch (2x3 * 3x2)
        using var gA = engine.AllocateSharedBuffer<float>([1f, 2f, 3f, 4f, 5f, 6f]);
        using var gB = engine.AllocateSharedBuffer<float>([7f, 8f, 9f, 10f, 11f, 12f]);
        using var gC = engine.AllocateSharedBuffer<float>(4);
        engine.DispatchGemm(gA, gB, gC, m: 2, n: 2, k: 3, alpha: 1.0f, beta: 0.0f);
        float[] gemmOut = new float[4];
        gC.CopyToHost(gemmOut);
        Assert.Equal([58f, 64f, 139f, 154f], gemmOut);

        // Softmax dispatch (2x3)
        using var smIn = engine.AllocateSharedBuffer<float>([1f, 2f, 3f, 0f, 0f, 0f]);
        using var smOut = engine.AllocateSharedBuffer<float>(6);
        engine.DispatchSoftmax(smIn, smOut, rows: 2, cols: 3);
        float[] smHost = new float[6];
        smOut.CopyToHost(smHost);
        Assert.Equal(1.0f, smHost[0] + smHost[1] + smHost[2], precision: 4);
        Assert.Equal(1f / 3f, smHost[3], precision: 4);

        // LayerNorm dispatch (1x4)
        using var lnIn = engine.AllocateSharedBuffer<float>([1f, 2f, 3f, 4f]);
        using var lnGamma = engine.AllocateSharedBuffer<float>([1f, 1f, 1f, 1f]);
        using var lnBeta = engine.AllocateSharedBuffer<float>([0f, 0f, 0f, 0f]);
        using var lnOut = engine.AllocateSharedBuffer<float>(4);
        engine.DispatchLayerNorm(lnIn, lnGamma, lnBeta, lnOut, rows: 1, cols: 4, eps: 1e-5f);
        float[] lnHost = new float[4];
        lnOut.CopyToHost(lnHost);
        float mean = (lnHost[0] + lnHost[1] + lnHost[2] + lnHost[3]) / 4f;
        Assert.Equal(0.0f, mean, precision: 4);

        engine.Synchronize();
        Assert.True(mock.CommittedCommandBuffers >= 4);
        Assert.True(mock.CompletedCommandBuffers >= 4);
    }

    [Fact]
    public void MetalComputeEngine_CompilationErrorAndDisposal_AreHandledCleanly()
    {
        using var mock = new MockMetalRuntime("Apple M3", MTLGPUFamily.Apple9)
        {
            SimulatedCompileError = "syntax error in MSL kernel"
        };
        using var engine = new MetalComputeEngine(mock);
        engine.Initialize();

        var ex = Assert.Throws<InvalidOperationException>(() =>
            engine.CompilePipeline("broken metal source", "bad_kernel"));
        Assert.Contains("syntax error", ex.Message);

        engine.Dispose();
        Assert.False(engine.IsInitialized);
        Assert.Throws<ObjectDisposedException>(() => engine.AllocateSharedBuffer<float>(4));
        Assert.Equal(0, mock.ActiveRetainedHandles);
    }

    private sealed class MockMetalRuntime : IMetalRuntime, IDisposable
    {
        private readonly string _deviceName;
        private readonly MTLGPUFamily _family;
        private readonly Dictionary<IntPtr, int> _refCounts = [];
        private readonly Dictionary<IntPtr, (IntPtr Ptr, nuint Len)> _buffers = [];
        private readonly Dictionary<IntPtr, string> _functions = [];
        private readonly Dictionary<IntPtr, string> _pipelines = [];
        private readonly Dictionary<IntPtr, EncoderState> _encoders = [];
        private long _nextHandle = 0x1000;

        public string? SimulatedCompileError { get; set; }
        public int CommittedCommandBuffers { get; private set; }
        public int CompletedCommandBuffers { get; private set; }
        public int ActiveRetainedHandles => _refCounts.Count;

        public MockMetalRuntime(string deviceName, MTLGPUFamily family)
        {
            _deviceName = deviceName;
            _family = family;
        }

        public bool IsAvailable => true;
        public int GetDeviceCount() => 1;

        public IntPtr CreateDevice(int deviceIndex = 0)
        {
            if (deviceIndex != 0) throw new ArgumentOutOfRangeException(nameof(deviceIndex));
            return AllocHandle();
        }

        public void RetainObject(IntPtr handle)
        {
            if (handle != IntPtr.Zero && _refCounts.TryGetValue(handle, out int count))
                _refCounts[handle] = count + 1;
        }

        public void ReleaseObject(IntPtr handle)
        {
            if (handle == IntPtr.Zero || !_refCounts.TryGetValue(handle, out int count))
                return;

            if (count <= 1)
            {
                _refCounts.Remove(handle);
                if (_buffers.Remove(handle, out var buf))
                {
                    NativeMemory.Free((void*)buf.Ptr);
                }
                _functions.Remove(handle);
                _pipelines.Remove(handle);
                _encoders.Remove(handle);
            }
            else
            {
                _refCounts[handle] = count - 1;
            }
        }

        public MetalDeviceProperties GetDeviceProperties(IntPtr device) =>
            new(_deviceName, HasUnifiedMemory: true, IsLowPower: false, IsHeadless: false,
                RecommendedMaxWorkingSetSize: 64UL * 1024 * 1024 * 1024,
                MaxThreadsPerThreadgroupWidth: 1024,
                HighestSupportedFamily: _family);

        public bool SupportsFamily(IntPtr device, MTLGPUFamily family) => family <= _family;

        public IntPtr CreateCommandQueue(IntPtr device) => AllocHandle();

        public IntPtr CreateSharedBuffer(IntPtr device, nuint byteLength)
        {
            nuint len = Math.Max((nuint)16, byteLength);
            IntPtr mem = (IntPtr)NativeMemory.AllocZeroed(len);
            IntPtr handle = AllocHandle();
            _buffers[handle] = (mem, len);
            return handle;
        }

        public IntPtr CreateSharedBufferWithBytes(IntPtr device, ReadOnlySpan<byte> data)
        {
            IntPtr handle = CreateSharedBuffer(device, (nuint)data.Length);
            if (!data.IsEmpty)
            {
                data.CopyTo(new Span<byte>((void*)_buffers[handle].Ptr, data.Length));
            }
            return handle;
        }

        public IntPtr GetBufferContents(IntPtr buffer) => _buffers[buffer].Ptr;
        public nuint GetBufferLength(IntPtr buffer) => _buffers[buffer].Len;

        public IntPtr CompileLibrary(IntPtr device, string mslSource, out string? errorMessage)
        {
            if (!string.IsNullOrEmpty(SimulatedCompileError))
            {
                errorMessage = SimulatedCompileError;
                return IntPtr.Zero;
            }
            errorMessage = null;
            return AllocHandle();
        }

        public IntPtr GetFunction(IntPtr library, string functionName)
        {
            IntPtr h = AllocHandle();
            _functions[h] = functionName;
            return h;
        }

        public IntPtr CreateComputePipelineState(IntPtr device, IntPtr function, out string? errorMessage)
        {
            errorMessage = null;
            IntPtr h = AllocHandle();
            _pipelines[h] = _functions[function];
            return h;
        }

        public nuint GetMaxTotalThreadsPerThreadgroup(IntPtr pipelineState) => 1024;
        public nuint GetThreadExecutionWidth(IntPtr pipelineState) => 32;

        public IntPtr CreateCommandBuffer(IntPtr commandQueue) => AllocHandle();

        public IntPtr CreateComputeCommandEncoder(IntPtr commandBuffer)
        {
            IntPtr h = AllocHandle();
            _encoders[h] = new EncoderState();
            return h;
        }

        public void SetComputePipelineState(IntPtr encoder, IntPtr pipelineState)
        {
            _encoders[encoder].KernelName = _pipelines[pipelineState];
        }

        public void SetBuffer(IntPtr encoder, IntPtr buffer, nuint offset, nuint index)
        {
            _encoders[encoder].Buffers[(int)index] = _buffers[buffer].Ptr + (nint)offset;
        }

        public void SetBytes(IntPtr encoder, ReadOnlySpan<byte> data, nuint index)
        {
            _encoders[encoder].InlineBytes[(int)index] = data.ToArray();
        }

        public void DispatchThreadgroups(IntPtr encoder, MTLSize threadgroupsPerGrid, MTLSize threadsPerThreadgroup)
        {
            ExecuteSimulatedKernel(_encoders[encoder]);
        }

        public void DispatchThreads(IntPtr encoder, MTLSize threadsPerGrid, MTLSize threadsPerThreadgroup)
        {
            ExecuteSimulatedKernel(_encoders[encoder]);
        }

        public void EndEncoding(IntPtr encoder) { }

        public void Commit(IntPtr commandBuffer)
        {
            CommittedCommandBuffers++;
        }

        public void WaitUntilCompleted(IntPtr commandBuffer)
        {
            CompletedCommandBuffers++;
        }

        private static void ExecuteSimulatedKernel(EncoderState enc)
        {
            switch (enc.KernelName)
            {
                case "vector_add":
                {
                    float* a = (float*)enc.Buffers[0];
                    float* b = (float*)enc.Buffers[1];
                    float* c = (float*)enc.Buffers[2];
                    uint count = BitConverter.ToUInt32(enc.InlineBytes[3], 0);
                    for (uint i = 0; i < count; i++) c[i] = a[i] + b[i];
                    break;
                }
                case "gemm_f32":
                {
                    float* a = (float*)enc.Buffers[0];
                    float* b = (float*)enc.Buffers[1];
                    float* c = (float*)enc.Buffers[2];
                    byte[] p = enc.InlineBytes[3];
                    uint m = BitConverter.ToUInt32(p, 0);
                    uint n = BitConverter.ToUInt32(p, 4);
                    uint k = BitConverter.ToUInt32(p, 8);
                    float alpha = BitConverter.ToSingle(p, 12);
                    float beta = BitConverter.ToSingle(p, 16);
                    for (uint i = 0; i < m; i++)
                    {
                        for (uint j = 0; j < n; j++)
                        {
                            float acc = 0f;
                            for (uint l = 0; l < k; l++) acc += a[i * k + l] * b[l * n + j];
                            float prev = beta != 0f ? c[i * n + j] : 0f;
                            c[i * n + j] = alpha * acc + beta * prev;
                        }
                    }
                    break;
                }
                case "softmax_f32":
                {
                    float* input = (float*)enc.Buffers[0];
                    float* output = (float*)enc.Buffers[1];
                    uint rows = BitConverter.ToUInt32(enc.InlineBytes[2], 0);
                    uint cols = BitConverter.ToUInt32(enc.InlineBytes[2], 4);
                    for (uint r = 0; r < rows; r++)
                    {
                        uint b = r * cols;
                        float max = float.NegativeInfinity;
                        for (uint c = 0; c < cols; c++) max = MathF.Max(max, input[b + c]);
                        float sum = 0f;
                        for (uint c = 0; c < cols; c++)
                        {
                            float e = MathF.Exp(input[b + c] - max);
                            output[b + c] = e;
                            sum += e;
                        }
                        for (uint c = 0; c < cols; c++) output[b + c] /= sum;
                    }
                    break;
                }
                case "layernorm_f32":
                {
                    float* input = (float*)enc.Buffers[0];
                    float* gamma = (float*)enc.Buffers[1];
                    float* beta = (float*)enc.Buffers[2];
                    float* output = (float*)enc.Buffers[3];
                    uint rows = BitConverter.ToUInt32(enc.InlineBytes[4], 0);
                    uint cols = BitConverter.ToUInt32(enc.InlineBytes[4], 4);
                    float eps = BitConverter.ToSingle(enc.InlineBytes[4], 8);
                    for (uint r = 0; r < rows; r++)
                    {
                        uint b = r * cols;
                        float mean = 0f;
                        for (uint c = 0; c < cols; c++) mean += input[b + c];
                        mean /= cols;
                        float var = 0f;
                        for (uint c = 0; c < cols; c++)
                        {
                            float d = input[b + c] - mean;
                            var += d * d;
                        }
                        float invStd = 1f / MathF.Sqrt(var / cols + eps);
                        for (uint c = 0; c < cols; c++)
                            output[b + c] = ((input[b + c] - mean) * invStd) * gamma[c] + beta[c];
                    }
                    break;
                }
            }
        }

        private IntPtr AllocHandle()
        {
            IntPtr h = (IntPtr)_nextHandle++;
            _refCounts[h] = 1;
            return h;
        }

        public void Dispose()
        {
            foreach (var buf in _buffers.Values)
            {
                NativeMemory.Free((void*)buf.Ptr);
            }
            _buffers.Clear();
            _refCounts.Clear();
        }

        private sealed class EncoderState
        {
            public string KernelName { get; set; } = string.Empty;
            public Dictionary<int, IntPtr> Buffers { get; } = [];
            public Dictionary<int, byte[]> InlineBytes { get; } = [];
        }
    }
}
