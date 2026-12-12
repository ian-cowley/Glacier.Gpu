using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using BenchmarkDotNet.Attributes;
using Glacier.Gpu.Common;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;

namespace Glacier.Gpu.Benchmarks;

[MemoryDiagnoser]
public unsafe class MetalAndDirectMlBenchmarks : IDisposable
{
    private DirectMlGraphDelegate _dmlDelegate = null!;
    private DirectMlGraphDefinition _graphDef = null!;
    private CompiledDirectMlGraph _compiledGraph = null!;
    private Dictionary<string, float[]> _graphInputs = null!;

    private BenchMockMetalRuntime _mockMetal = null!;
    private MetalComputeEngine _metalEngine = null!;
    private GpuBuffer<float> _metalA = null!;
    private GpuBuffer<float> _metalB = null!;
    private GpuBuffer<float> _metalC = null!;
    private GpuBuffer<float> _gemmA = null!;
    private GpuBuffer<float> _gemmB = null!;
    private GpuBuffer<float> _gemmC = null!;

    [GlobalSetup]
    public void Setup()
    {
        var npuAdapters = new List<DirectMlDriver.DxgiAdapterInfo>
        {
            new() { Index = 0, Description = "Intel(R) AI Boost NPU", VendorId = 0x8086, IsIntegrated = true, IsNpu = true }
        };

        _dmlDelegate = new DirectMlGraphDelegate(
            DirectMlAdapterPreference.AutoNpuFirst,
            allowSoftwareFallback: true,
            overrideAdapters: npuAdapters,
            overrideDirectMlAvailable: false);

        _graphDef = DirectMlGraphDelegate.CreateBuilder()
            .AddInput("x", 64, 128)
            .AddInput("w", 128, 64)
            .AddInput("bias", 64)
            .AddGemm("x", "w", "gemm_out")
            .AddElementWiseAdd("gemm_out", "bias", "biased")
            .AddActivationRelu("biased", "relu_out")
            .Build("relu_out");

        _compiledGraph = _dmlDelegate.Compile(_graphDef);

        float[] x = new float[64 * 128];
        float[] w = new float[128 * 64];
        float[] bias = new float[64];
        for (int i = 0; i < x.Length; i++) x[i] = (i % 13) * 0.05f;
        for (int i = 0; i < w.Length; i++) w[i] = ((i % 7) - 3) * 0.05f;
        for (int i = 0; i < bias.Length; i++) bias[i] = 0.1f;

        _graphInputs = new Dictionary<string, float[]>
        {
            ["x"] = x,
            ["w"] = w,
            ["bias"] = bias
        };

        _mockMetal = new BenchMockMetalRuntime();
        _metalEngine = new MetalComputeEngine(_mockMetal, 0);
        _metalEngine.Initialize();

        _metalA = _metalEngine.AllocateSharedBuffer<float>(4096);
        _metalB = _metalEngine.AllocateSharedBuffer<float>(4096);
        _metalC = _metalEngine.AllocateSharedBuffer<float>(4096);

        _gemmA = _metalEngine.AllocateSharedBuffer<float>(32 * 32);
        _gemmB = _metalEngine.AllocateSharedBuffer<float>(32 * 32);
        _gemmC = _metalEngine.AllocateSharedBuffer<float>(32 * 32);

        _metalEngine.CompilePipeline(MetalKernelSources.VectorAddMsl, "vector_add");
        _metalEngine.CompilePipeline(MetalKernelSources.GemmF32Msl, "gemm_f32");
    }

    [Benchmark(Description = "DirectMlGraphDelegate Build+Compile (GEMM + Add + ReLU)")]
    public DirectMlExecutionMode DirectMlGraphCompile()
    {
        var def = DirectMlGraphDelegate.CreateBuilder()
            .AddInput("x", 64, 128)
            .AddInput("w", 128, 64)
            .AddInput("bias", 64)
            .AddGemm("x", "w", "gemm_out")
            .AddElementWiseAdd("gemm_out", "bias", "biased")
            .AddActivationRelu("biased", "relu_out")
            .Build("relu_out");
        using var compiled = _dmlDelegate.Compile(def);
        return compiled.ExecutionMode;
    }

    [Benchmark(Description = "DirectMlGraphDelegate Execute Fallback (64x128x64 GEMM+Add+ReLU)")]
    public float DirectMlGraphExecute()
    {
        var outputs = _compiledGraph.Execute(_graphInputs);
        return outputs["relu_out"][0];
    }

    [Benchmark(Description = "MetalComputeEngine Mock DispatchVectorAdd (4096 floats)")]
    public void MetalMockDispatchVectorAdd()
    {
        _metalEngine.DispatchVectorAdd(_metalA, _metalB, _metalC, 4096);
    }

    [Benchmark(Description = "MetalComputeEngine Mock DispatchGemm (32x32)")]
    public void MetalMockDispatchGemm()
    {
        _metalEngine.DispatchGemm(_gemmA, _gemmB, _gemmC, 32, 32, 32);
    }

    [GlobalCleanup]
    public void Dispose()
    {
        _metalA?.Dispose();
        _metalB?.Dispose();
        _metalC?.Dispose();
        _gemmA?.Dispose();
        _gemmB?.Dispose();
        _gemmC?.Dispose();
        _metalEngine?.Dispose();
        _mockMetal?.Dispose();
        _compiledGraph?.Dispose();
        _dmlDelegate?.Dispose();
    }

    private sealed class BenchMockMetalRuntime : IMetalRuntime, IDisposable
    {
        private readonly Dictionary<IntPtr, IntPtr> _buffers = [];
        private long _nextHandle = 0x2000;

        public bool IsAvailable => true;
        public int GetDeviceCount() => 1;
        public IntPtr CreateDevice(int deviceIndex = 0) => (IntPtr)_nextHandle++;
        public void RetainObject(IntPtr handle) { }

        public void ReleaseObject(IntPtr handle)
        {
            if (_buffers.Remove(handle, out IntPtr ptr))
                NativeMemory.Free((void*)ptr);
        }

        public MetalDeviceProperties GetDeviceProperties(IntPtr device) =>
            new("Apple M4 Max", true, false, false, 64UL * 1024 * 1024 * 1024, 1024, MTLGPUFamily.Apple9);

        public bool SupportsFamily(IntPtr device, MTLGPUFamily family) => family <= MTLGPUFamily.Apple9;
        public IntPtr CreateCommandQueue(IntPtr device) => (IntPtr)_nextHandle++;

        public IntPtr CreateSharedBuffer(IntPtr device, nuint byteLength)
        {
            nuint len = Math.Max((nuint)16, byteLength);
            IntPtr ptr = (IntPtr)NativeMemory.AllocZeroed(len);
            IntPtr h = (IntPtr)_nextHandle++;
            _buffers[h] = ptr;
            return h;
        }

        public IntPtr CreateSharedBufferWithBytes(IntPtr device, ReadOnlySpan<byte> data)
        {
            IntPtr h = CreateSharedBuffer(device, (nuint)data.Length);
            if (!data.IsEmpty)
                data.CopyTo(new Span<byte>((void*)_buffers[h], data.Length));
            return h;
        }

        public IntPtr GetBufferContents(IntPtr buffer) => _buffers[buffer];
        public nuint GetBufferLength(IntPtr buffer) => 0;
        public IntPtr CompileLibrary(IntPtr device, string mslSource, out string? errorMessage) { errorMessage = null; return (IntPtr)_nextHandle++; }
        public IntPtr GetFunction(IntPtr library, string functionName) => (IntPtr)_nextHandle++;
        public IntPtr CreateComputePipelineState(IntPtr device, IntPtr function, out string? errorMessage) { errorMessage = null; return (IntPtr)_nextHandle++; }
        public nuint GetMaxTotalThreadsPerThreadgroup(IntPtr pipelineState) => 1024;
        public nuint GetThreadExecutionWidth(IntPtr pipelineState) => 32;
        public IntPtr CreateCommandBuffer(IntPtr commandQueue) => (IntPtr)_nextHandle++;
        public IntPtr CreateComputeCommandEncoder(IntPtr commandBuffer) => (IntPtr)_nextHandle++;
        public void SetComputePipelineState(IntPtr encoder, IntPtr pipelineState) { }
        public void SetBuffer(IntPtr encoder, IntPtr buffer, nuint offset, nuint index) { }
        public void SetBytes(IntPtr encoder, ReadOnlySpan<byte> data, nuint index) { }
        public void DispatchThreadgroups(IntPtr encoder, MTLSize threadgroupsPerGrid, MTLSize threadsPerThreadgroup) { }
        public void DispatchThreads(IntPtr encoder, MTLSize threadsPerGrid, MTLSize threadsPerThreadgroup) { }
        public void EndEncoding(IntPtr encoder) { }
        public void Commit(IntPtr commandBuffer) { }
        public void WaitUntilCompleted(IntPtr commandBuffer) { }

        public void Dispose()
        {
            foreach (var ptr in _buffers.Values)
                NativeMemory.Free((void*)ptr);
            _buffers.Clear();
        }
    }
}
