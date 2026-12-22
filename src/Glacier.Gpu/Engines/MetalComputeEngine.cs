// <copyright file="MetalComputeEngine.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Glacier.Gpu.Common;
using Glacier.Gpu.Drivers;

namespace Glacier.Gpu.Engines;

/// <summary>
/// Built-in Metal Shading Language (MSL) compute kernels for Apple Silicon UMA execution.
/// </summary>
public static class MetalKernelSources
{
    public const string VectorAddMsl = """
        #include <metal_stdlib>
        using namespace metal;

        kernel void vector_add(
            device const float* a [[buffer(0)]],
            device const float* b [[buffer(1)]],
            device float* c [[buffer(2)]],
            constant uint& count [[buffer(3)]],
            uint gid [[thread_position_in_grid]])
        {
            uint baseIdx = gid * 4u;
            if (baseIdx + 4u <= count) {
                float4 va = *(device const float4*)(a + baseIdx);
                float4 vb = *(device const float4*)(b + baseIdx);
                *(device float4*)(c + baseIdx) = va + vb;
            } else {
                for (uint i = baseIdx; i < count; ++i) {
                    c[i] = a[i] + b[i];
                }
            }
        }
        """;

    public const string ElementwiseMsl = """
        #include <metal_stdlib>
        using namespace metal;

        struct ElementwiseParams {
            uint count;
            float alpha;
            float beta;
        };

        kernel void elementwise_mul_add(
            device const float* a [[buffer(0)]],
            device const float* b [[buffer(1)]],
            device float* c [[buffer(2)]],
            constant ElementwiseParams& params [[buffer(3)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid < params.count) {
                c[gid] = fma(a[gid], params.alpha, b[gid] * params.beta);
            }
        }

        kernel void elementwise_relu(
            device const float* input [[buffer(0)]],
            device float* output [[buffer(1)]],
            constant uint& count [[buffer(2)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid < count) {
                output[gid] = max(input[gid], 0.0f);
            }
        }

        kernel void elementwise_gelu(
            device const float* input [[buffer(0)]],
            device float* output [[buffer(1)]],
            constant uint& count [[buffer(2)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid < count) {
                float x = input[gid];
                const float kSqrt2OverPi = 0.7978845608f;
                float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
                output[gid] = 0.5f * x * (1.0f + tanh(inner));
            }
        }
        """;

    public const string GemmF32Msl = """
        #include <metal_stdlib>
        #include <metal_simdgroup_matrix>
        using namespace metal;

        struct GemmParams {
            uint M;
            uint N;
            uint K;
            float alpha;
            float beta;
        };

        // 32x32 output tile across 4 simdgroups (128 threads) using 8x8 simdgroup_matrix units.
        kernel void gemm_f32(
            device const float* A [[buffer(0)]],
            device const float* B [[buffer(1)]],
            device float* C [[buffer(2)]],
            constant GemmParams& params [[buffer(3)]],
            uint tidLinear [[thread_index_in_threadgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]],
            uint2 tgid [[threadgroup_position_in_grid]])
        {
            constexpr uint BM = 32u;
            constexpr uint BN = 32u;
            constexpr uint BK = 16u;
            constexpr uint SA_STRIDE = 20u;
            constexpr uint SB_STRIDE = 36u;

            threadgroup float tileA[BM * SA_STRIDE];
            threadgroup float tileB[BK * SB_STRIDE];
            threadgroup float tileC[4u * 64u];

            uint blockRow = tgid.y * BM;
            uint blockCol = tgid.x * BN;
            uint sgRow = (simdId >> 1) * 16u;
            uint sgCol = (simdId & 1u) * 16u;

            simdgroup_matrix<float, 8, 8> acc[2][2];
            for (uint ti = 0; ti < 2u; ++ti)
                for (uint tj = 0; tj < 2u; ++tj)
                    acc[ti][tj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            for (uint kBase = 0; kBase < params.K; kBase += BK) {
                for (uint idx = tidLinear; idx < BM * BK; idx += 128u) {
                    uint r = idx >> 4;
                    uint c = idx & 15u;
                    uint gr = blockRow + r;
                    uint gc = kBase + c;
                    tileA[r * SA_STRIDE + c] = (gr < params.M && gc < params.K) ? A[ulong(gr) * params.K + gc] : 0.0f;
                }
                for (uint idx = tidLinear; idx < BK * BN; idx += 128u) {
                    uint r = idx >> 5;
                    uint c = idx & 31u;
                    uint gr = kBase + r;
                    uint gc = blockCol + c;
                    tileB[r * SB_STRIDE + c] = (gr < params.K && gc < params.N) ? B[ulong(gr) * params.N + gc] : 0.0f;
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0; kk < BK; kk += 8u) {
                    simdgroup_matrix<float, 8, 8> fragA[2];
                    simdgroup_matrix<float, 8, 8> fragB[2];
                    for (uint ti = 0; ti < 2u; ++ti)
                        simdgroup_load(fragA[ti], &tileA[(sgRow + ti * 8u) * SA_STRIDE + kk], SA_STRIDE);
                    for (uint tj = 0; tj < 2u; ++tj)
                        simdgroup_load(fragB[tj], &tileB[kk * SB_STRIDE + sgCol + tj * 8u], SB_STRIDE);
                    for (uint ti = 0; ti < 2u; ++ti)
                        for (uint tj = 0; tj < 2u; ++tj)
                            simdgroup_multiply_accumulate(acc[ti][tj], fragA[ti], fragB[tj], acc[ti][tj]);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            threadgroup float* sgOut = &tileC[simdId * 64u];
            uint lane = tidLinear & 31u;
            bool fullTile = (blockRow + BM <= params.M) && (blockCol + BN <= params.N);

            if (fullTile && params.alpha == 1.0f && params.beta == 0.0f) {
                for (uint ti = 0; ti < 2u; ++ti)
                    for (uint tj = 0; tj < 2u; ++tj)
                        simdgroup_store(acc[ti][tj], &C[ulong(blockRow + sgRow + ti * 8u) * params.N + blockCol + sgCol + tj * 8u], params.N);
            } else {
                for (uint ti = 0; ti < 2u; ++ti) {
                    for (uint tj = 0; tj < 2u; ++tj) {
                        simdgroup_store(acc[ti][tj], sgOut, 8u);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        uint baseR = blockRow + sgRow + ti * 8u;
                        uint baseC = blockCol + sgCol + tj * 8u;
                        for (uint e = lane; e < 64u; e += 32u) {
                            uint gr = baseR + (e >> 3);
                            uint gc = baseC + (e & 7u);
                            if (gr < params.M && gc < params.N) {
                                ulong cIdx = ulong(gr) * params.N + gc;
                                float prev = (params.beta != 0.0f) ? C[cIdx] : 0.0f;
                                C[cIdx] = params.alpha * sgOut[e] + params.beta * prev;
                            }
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
        }
        """;

    public const string SoftmaxF32Msl = """
        #include <metal_stdlib>
        using namespace metal;

        struct SoftmaxParams {
            uint rows;
            uint cols;
        };

        kernel void softmax_f32(
            device const float* input [[buffer(0)]],
            device float* output [[buffer(1)]],
            constant SoftmaxParams& params [[buffer(2)]],
            uint row [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint tgSize [[threads_per_threadgroup]])
        {
            if (row >= params.rows) {
                return;
            }

            threadgroup float shared[256];
            float localMax = -INFINITY;
            uint baseIdx = row * params.cols;

            for (uint c = tid; c < params.cols; c += tgSize) {
                localMax = max(localMax, input[baseIdx + c]);
            }
            shared[tid] = localMax;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint stride = tgSize >> 1; stride > 0u; stride >>= 1) {
                if (tid < stride) {
                    shared[tid] = max(shared[tid], shared[tid + stride]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            float rowMax = shared[0];
            float localSum = 0.0f;
            for (uint c = tid; c < params.cols; c += tgSize) {
                float e = exp(input[baseIdx + c] - rowMax);
                output[baseIdx + c] = e;
                localSum += e;
            }
            shared[tid] = localSum;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint stride = tgSize >> 1; stride > 0u; stride >>= 1) {
                if (tid < stride) {
                    shared[tid] += shared[tid + stride];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            float invSum = 1.0f / max(shared[0], 1e-12f);
            for (uint c = tid; c < params.cols; c += tgSize) {
                output[baseIdx + c] *= invSum;
            }
        }
        """;

    public const string LayerNormF32Msl = """
        #include <metal_stdlib>
        using namespace metal;

        struct LayerNormParams {
            uint rows;
            uint cols;
            float eps;
        };

        kernel void layernorm_f32(
            device const float* input [[buffer(0)]],
            device const float* gamma [[buffer(1)]],
            device const float* beta [[buffer(2)]],
            device float* output [[buffer(3)]],
            constant LayerNormParams& params [[buffer(4)]],
            uint row [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint tgSize [[threads_per_threadgroup]])
        {
            if (row >= params.rows || params.cols == 0u) {
                return;
            }

            threadgroup float shared[256];
            uint baseIdx = row * params.cols;

            float localSum = 0.0f;
            for (uint c = tid; c < params.cols; c += tgSize) {
                localSum += input[baseIdx + c];
            }
            shared[tid] = localSum;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint stride = tgSize >> 1; stride > 0u; stride >>= 1) {
                if (tid < stride) {
                    shared[tid] += shared[tid + stride];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            float mean = shared[0] / float(params.cols);
            float localVar = 0.0f;
            for (uint c = tid; c < params.cols; c += tgSize) {
                float d = input[baseIdx + c] - mean;
                localVar = fma(d, d, localVar);
            }
            shared[tid] = localVar;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint stride = tgSize >> 1; stride > 0u; stride >>= 1) {
                if (tid < stride) {
                    shared[tid] += shared[tid + stride];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            float invStd = rsqrt(shared[0] / float(params.cols) + params.eps);
            for (uint c = tid; c < params.cols; c += tgSize) {
                float norm = (input[baseIdx + c] - mean) * invStd;
                output[baseIdx + c] = fma(norm, gamma[c], beta[c]);
            }
        }
        """;
}

/// <summary>
/// Compiled Apple Metal compute pipeline handle and threadgroup limits.
/// </summary>
public sealed class MetalComputePipeline : IDisposable
{
    private readonly IMetalRuntime _runtime;
    private IntPtr _library;
    private IntPtr _function;
    private IntPtr _pipelineState;
    private bool _disposed;

    public string FunctionName { get; }
    public IntPtr PipelineStateHandle => _pipelineState;
    public nuint MaxTotalThreadsPerThreadgroup { get; }
    public nuint ThreadExecutionWidth { get; }
    public bool IsDisposed => _disposed;

    internal MetalComputePipeline(
        IMetalRuntime runtime,
        string functionName,
        IntPtr library,
        IntPtr function,
        IntPtr pipelineState,
        nuint maxTotalThreadsPerThreadgroup,
        nuint threadExecutionWidth)
    {
        _runtime = runtime;
        FunctionName = functionName;
        _library = library;
        _function = function;
        _pipelineState = pipelineState;
        MaxTotalThreadsPerThreadgroup = maxTotalThreadsPerThreadgroup;
        ThreadExecutionWidth = threadExecutionWidth;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_pipelineState != IntPtr.Zero)
        {
            _runtime.ReleaseObject(_pipelineState);
            _pipelineState = IntPtr.Zero;
        }
        if (_function != IntPtr.Zero)
        {
            _runtime.ReleaseObject(_function);
            _function = IntPtr.Zero;
        }
        if (_library != IntPtr.Zero)
        {
            _runtime.ReleaseObject(_library);
            _library = IntPtr.Zero;
        }
    }
}

/// <summary>
/// Buffer binding entry for a Metal compute dispatch.
/// </summary>
public readonly record struct MetalBufferBinding(IntPtr BufferHandle, nuint Offset, nuint Index);

/// <summary>
/// Apple Silicon Metal GPU compute execution engine (<c>MTLStorageModeShared</c> zero-copy UMA buffers,
/// runtime MSL compilation, <c>MTLComputePipelineState</c> caching, and command buffer/encoder dispatch).
/// </summary>
public sealed unsafe class MetalComputeEngine : IGpuEngine
{
    private readonly IMetalRuntime _runtime;
    private readonly int _deviceIndex;
    private readonly ConcurrentDictionary<string, MetalComputePipeline> _pipelineCache = new(StringComparer.Ordinal);
    private readonly List<IntPtr> _ownedCommandBuffers = [];

    private MetalComputePipeline? _psoVectorAdd;
    private MetalComputePipeline? _psoGemmF32;
    private MetalComputePipeline? _psoSoftmaxF32;
    private MetalComputePipeline? _psoLayerNormF32;

    private IntPtr _device;
    private IntPtr _commandQueue;
    private GpuDeviceInfo? _deviceInfo;
    private AppleSiliconFamilyInfo? _familyInfo;
    private bool _initialized;
    private bool _disposed;

    public GpuDeviceInfo DeviceInfo => _deviceInfo ?? throw new InvalidOperationException("Engine not initialized.");
    public AppleSiliconFamilyInfo FamilyInfo => _familyInfo ?? throw new InvalidOperationException("Engine not initialized.");
    public IntPtr DeviceHandle => _device;
    public IntPtr CommandQueueHandle => _commandQueue;
    public bool IsInitialized => _initialized && !_disposed;

    public MetalComputeEngine(int deviceIndex = 0)
        : this(MetalDriver.NativeRuntime, deviceIndex)
    {
    }

    public MetalComputeEngine(IMetalRuntime runtime, int deviceIndex = 0)
    {
        _runtime = runtime ?? throw new ArgumentNullException(nameof(runtime));
        if (deviceIndex < 0)
            throw new ArgumentOutOfRangeException(nameof(deviceIndex), "Device index must be non-negative.");
        _deviceIndex = deviceIndex;
    }

    public void Initialize()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_initialized) return;

        if (!_runtime.IsAvailable)
            throw new PlatformNotSupportedException("Apple Metal runtime is not available on this host.");

        _device = _runtime.CreateDevice(_deviceIndex);
        if (_device == IntPtr.Zero)
            throw new PlatformNotSupportedException($"Failed to acquire Metal device at index {_deviceIndex}.");

        try
        {
            _commandQueue = _runtime.CreateCommandQueue(_device);
            var props = _runtime.GetDeviceProperties(_device);
            _familyInfo = MetalDriver.ResolveAppleGpuFamily(props.Name, fam => _runtime.SupportsFamily(_device, fam));

            _deviceInfo = new GpuDeviceInfo(
                DeviceName: props.Name,
                DeviceType: GpuDeviceType.AppleSiliconMetal,
                Architecture: _familyInfo.Architecture,
                ComputeUnitsOrSms: _familyInfo.EstimatedGpuCores,
                TotalMemoryBytes: (long)Math.Min(props.RecommendedMaxWorkingSetSize, (ulong)long.MaxValue),
                IsUnifiedMemory: props.HasUnifiedMemory,
                SupportsPersistentRingBuffer: false,
                SupportsIntegerDotProduct: _familyInfo.MetalGpuFamily >= MTLGPUFamily.Apple8,
                PreferDeviceLocalStaging: !props.HasUnifiedMemory
            );

            _initialized = true;
        }
        catch
        {
            CleanupHandles();
            throw;
        }
    }

    /// <summary>
    /// Allocates a zero-copy <c>MTLStorageModeShared</c> GPU buffer wrapped in <see cref="GpuBuffer{T}"/>.
    /// </summary>
    public GpuBuffer<T> AllocateSharedBuffer<T>(int elementCount) where T : unmanaged
    {
        EnsureReady();
        if (elementCount < 0)
            throw new ArgumentOutOfRangeException(nameof(elementCount), "Element count must be non-negative.");

        nuint byteLen = checked((nuint)((ulong)elementCount * (ulong)sizeof(T)));
        IntPtr mtlBuffer = _runtime.CreateSharedBuffer(_device, byteLen);
        IntPtr contents = _runtime.GetBufferContents(mtlBuffer);
        if (elementCount > 0 && contents == IntPtr.Zero)
        {
            _runtime.ReleaseObject(mtlBuffer);
            throw new InvalidOperationException("Metal shared buffer returned null contents pointer.");
        }

        // Store the native MTLBuffer handle in DevicePointer? Wait: GpuBuffer uses DevicePointer
        // for DMA/native handle and UnderlyingResource or HostPointer for CPU access.
        // We keep contents in DevicePointer (UMA shared virtual address) and manage MTLBuffer via Disposable wrapper!
        var lease = new MetalNativeHandleLease(_runtime, mtlBuffer);
        return new GpuBuffer<T>(
            devicePointer: contents,
            gpuVirtualAddress: (ulong)contents,
            elementCount: elementCount,
            deviceType: GpuDeviceType.AppleSiliconMetal,
            backendKind: GpuBackendKind.Metal,
            deviceOrdinal: _deviceIndex,
            hipContext: IntPtr.Zero,
            freeAction: null,
            underlyingResource: lease,
            backendState: this);
    }

    /// <summary>
    /// Allocates a zero-copy <c>MTLStorageModeShared</c> buffer populated from host data.
    /// </summary>
    public GpuBuffer<T> AllocateSharedBuffer<T>(ReadOnlySpan<T> initialData) where T : unmanaged
    {
        EnsureReady();
        ReadOnlySpan<byte> bytes = MemoryMarshal.AsBytes(initialData);
        IntPtr mtlBuffer = _runtime.CreateSharedBufferWithBytes(_device, bytes);
        IntPtr contents = _runtime.GetBufferContents(mtlBuffer);
        if (!initialData.IsEmpty && contents == IntPtr.Zero)
        {
            _runtime.ReleaseObject(mtlBuffer);
            throw new InvalidOperationException("Metal shared buffer returned null contents pointer.");
        }

        var lease = new MetalNativeHandleLease(_runtime, mtlBuffer);
        return new GpuBuffer<T>(
            devicePointer: contents,
            gpuVirtualAddress: (ulong)contents,
            elementCount: initialData.Length,
            deviceType: GpuDeviceType.AppleSiliconMetal,
            backendKind: GpuBackendKind.Metal,
            deviceOrdinal: _deviceIndex,
            hipContext: IntPtr.Zero,
            freeAction: null,
            underlyingResource: lease,
            backendState: this);
    }

    /// <summary>
    /// Allocates a zero-copy unified memory block backed by <c>MTLStorageModeShared</c>.
    /// </summary>
    public UnifiedMemoryBlock<T> AllocateUnifiedMemory<T>(int elementCount) where T : unmanaged
    {
        EnsureReady();
        if (elementCount < 0)
            throw new ArgumentOutOfRangeException(nameof(elementCount), "Element count must be non-negative.");

        nuint byteLen = checked((nuint)((ulong)elementCount * (ulong)sizeof(T)));
        IntPtr mtlBuffer = _runtime.CreateSharedBuffer(_device, byteLen);
        IntPtr contents = _runtime.GetBufferContents(mtlBuffer);
        if (elementCount > 0 && contents == IntPtr.Zero)
        {
            _runtime.ReleaseObject(mtlBuffer);
            throw new InvalidOperationException("Metal shared buffer returned null contents pointer.");
        }

        return new UnifiedMemoryBlock<T>(
            hostPtr: contents,
            devPtr: mtlBuffer,
            elementCount: elementCount,
            freeAction: _ => _runtime.ReleaseObject(mtlBuffer));
    }

    /// <summary>
    /// Compiles and caches an MSL compute pipeline for the specified kernel entry point.
    /// </summary>
    public MetalComputePipeline CompilePipeline(string mslSource, string functionName)
    {
        EnsureReady();
        ArgumentException.ThrowIfNullOrWhiteSpace(mslSource);
        ArgumentException.ThrowIfNullOrWhiteSpace(functionName);

        string cacheKey = $"{functionName}::{mslSource.Length}:{StringComparer.Ordinal.GetHashCode(mslSource)}";
        if (_pipelineCache.TryGetValue(cacheKey, out var cached) && !cached.IsDisposed)
        {
            return cached;
        }

        IntPtr library = _runtime.CompileLibrary(_device, mslSource, out string? libErr);
        if (library == IntPtr.Zero)
            throw new InvalidOperationException($"Metal MSL compilation failed: {libErr ?? "unknown error"}");

        IntPtr function = IntPtr.Zero;
        IntPtr pso = IntPtr.Zero;
        try
        {
            function = _runtime.GetFunction(library, functionName);
            if (function == IntPtr.Zero)
                throw new InvalidOperationException($"Metal kernel function '{functionName}' not found in compiled library.");

            pso = _runtime.CreateComputePipelineState(_device, function, out string? psoErr);
            if (pso == IntPtr.Zero)
                throw new InvalidOperationException($"Metal compute pipeline creation failed for '{functionName}': {psoErr ?? "unknown error"}");

            nuint maxThreads = _runtime.GetMaxTotalThreadsPerThreadgroup(pso);
            nuint simdWidth = _runtime.GetThreadExecutionWidth(pso);

            var pipeline = new MetalComputePipeline(
                _runtime,
                functionName,
                library,
                function,
                pso,
                maxThreads == 0 ? 256 : maxThreads,
                simdWidth == 0 ? 32 : simdWidth);

            _pipelineCache[cacheKey] = pipeline;
            return pipeline;
        }
        catch
        {
            if (pso != IntPtr.Zero) _runtime.ReleaseObject(pso);
            if (function != IntPtr.Zero) _runtime.ReleaseObject(function);
            _runtime.ReleaseObject(library);
            throw;
        }
    }

    /// <summary>
    /// Encodes and submits a compute dispatch using explicit threadgroup counts and waits for completion if requested.
    /// </summary>
    public void DispatchCompute(
        MetalComputePipeline pipeline,
        MTLSize threadgroupsPerGrid,
        MTLSize threadsPerThreadgroup,
        ReadOnlySpan<MetalBufferBinding> buffers,
        ReadOnlySpan<byte> inlineConstantBytes = default,
        nuint inlineConstantIndex = 0,
        bool waitForCompletion = true)
    {
        EnsureReady();
        ArgumentNullException.ThrowIfNull(pipeline);
        ObjectDisposedException.ThrowIf(pipeline.IsDisposed, pipeline);

        if (waitForCompletion && _runtime is MetalDriver.NativeMetalRuntime nativeRt)
        {
            nativeRt.DispatchThreadgroupsSync(
                _commandQueue,
                pipeline.PipelineStateHandle,
                threadgroupsPerGrid,
                threadsPerThreadgroup,
                buffers,
                inlineConstantBytes,
                inlineConstantIndex);
            return;
        }

        IntPtr cmdBuffer = _runtime.CreateCommandBuffer(_commandQueue);
        IntPtr encoder = IntPtr.Zero;
        try
        {
            encoder = _runtime.CreateComputeCommandEncoder(cmdBuffer);
            _runtime.SetComputePipelineState(encoder, pipeline.PipelineStateHandle);

            for (int i = 0; i < buffers.Length; i++)
            {
                ref readonly var b = ref buffers[i];
                _runtime.SetBuffer(encoder, b.BufferHandle, b.Offset, b.Index);
            }

            if (!inlineConstantBytes.IsEmpty)
            {
                _runtime.SetBytes(encoder, inlineConstantBytes, inlineConstantIndex);
            }

            _runtime.DispatchThreadgroups(encoder, threadgroupsPerGrid, threadsPerThreadgroup);
            _runtime.EndEncoding(encoder);
        }
        finally
        {
            if (encoder != IntPtr.Zero)
            {
                _runtime.ReleaseObject(encoder);
            }
        }

        _runtime.Commit(cmdBuffer);
        if (waitForCompletion)
        {
            try
            {
                _runtime.WaitUntilCompleted(cmdBuffer);
            }
            finally
            {
                _runtime.ReleaseObject(cmdBuffer);
            }
        }
        else
        {
            lock (_ownedCommandBuffers)
            {
                _ownedCommandBuffers.Add(cmdBuffer);
            }
        }
    }

    /// <summary>
    /// Dispatches the built-in <c>vector_add</c> MSL kernel on shared Metal buffers.
    /// </summary>
    public void DispatchVectorAdd(GpuBuffer<float> a, GpuBuffer<float> b, GpuBuffer<float> c, uint count)
    {
        EnsureSharedMetalBuffer(a, nameof(a));
        EnsureSharedMetalBuffer(b, nameof(b));
        EnsureSharedMetalBuffer(c, nameof(c));

        var pipeline = _psoVectorAdd;
        if (pipeline == null || pipeline.IsDisposed)
        {
            pipeline = CompilePipeline(MetalKernelSources.VectorAddMsl, "vector_add");
            _psoVectorAdd = pipeline;
        }

        uint tgWidth = (uint)Math.Min(256, (int)pipeline.MaxTotalThreadsPerThreadgroup);
        uint vecCount = (count + 3u) / 4u;
        uint numGroups = Math.Max(1u, (vecCount + tgWidth - 1u) / tgWidth);

        Span<MetalBufferBinding> bindings =
        [
            new(ExtractMetalBufferHandle(a), 0, 0),
            new(ExtractMetalBufferHandle(b), 0, 1),
            new(ExtractMetalBufferHandle(c), 0, 2)
        ];

        uint countVal = count;
        ReadOnlySpan<byte> countBytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref countVal, 1));
        DispatchCompute(
            pipeline,
            MTLSize.Create1D(numGroups),
            MTLSize.Create1D(tgWidth),
            bindings,
            countBytes,
            inlineConstantIndex: 3);
    }

    /// <summary>
    /// Dispatches the built-in tiled <c>gemm_f32</c> MSL kernel (<c>C = alpha * A * B + beta * C</c>).
    /// </summary>
    public void DispatchGemm(
        GpuBuffer<float> a,
        GpuBuffer<float> b,
        GpuBuffer<float> c,
        uint m,
        uint n,
        uint k,
        float alpha = 1.0f,
        float beta = 0.0f)
    {
        EnsureSharedMetalBuffer(a, nameof(a));
        EnsureSharedMetalBuffer(b, nameof(b));
        EnsureSharedMetalBuffer(c, nameof(c));

        var pipeline = _psoGemmF32;
        if (pipeline == null || pipeline.IsDisposed)
        {
            pipeline = CompilePipeline(MetalKernelSources.GemmF32Msl, "gemm_f32");
            _psoGemmF32 = pipeline;
        }

        const uint tile = 32;
        uint groupsX = Math.Max(1u, (n + tile - 1u) / tile);
        uint groupsY = Math.Max(1u, (m + tile - 1u) / tile);

        Span<MetalBufferBinding> bindings =
        [
            new(ExtractMetalBufferHandle(a), 0, 0),
            new(ExtractMetalBufferHandle(b), 0, 1),
            new(ExtractMetalBufferHandle(c), 0, 2)
        ];

        var p = new GemmParamsNative(m, n, k, alpha, beta);
        ReadOnlySpan<byte> paramBytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1));
        DispatchCompute(
            pipeline,
            MTLSize.Create2D(groupsX, groupsY),
            MTLSize.Create1D(128),
            bindings,
            paramBytes,
            inlineConstantIndex: 3);
    }

    /// <summary>
    /// Dispatches the built-in row-parallel <c>softmax_f32</c> MSL kernel.
    /// </summary>
    public void DispatchSoftmax(GpuBuffer<float> input, GpuBuffer<float> output, uint rows, uint cols)
    {
        EnsureSharedMetalBuffer(input, nameof(input));
        EnsureSharedMetalBuffer(output, nameof(output));

        var pipeline = _psoSoftmaxF32;
        if (pipeline == null || pipeline.IsDisposed)
        {
            pipeline = CompilePipeline(MetalKernelSources.SoftmaxF32Msl, "softmax_f32");
            _psoSoftmaxF32 = pipeline;
        }

        Span<MetalBufferBinding> bindings =
        [
            new(ExtractMetalBufferHandle(input), 0, 0),
            new(ExtractMetalBufferHandle(output), 0, 1)
        ];

        var p = new SoftmaxParamsNative(rows, cols);
        ReadOnlySpan<byte> paramBytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1));
        DispatchCompute(
            pipeline,
            MTLSize.Create1D(Math.Max(1u, rows)),
            MTLSize.Create1D(256),
            bindings,
            paramBytes,
            inlineConstantIndex: 2);
    }

    /// <summary>
    /// Dispatches the built-in <c>layernorm_f32</c> MSL kernel.
    /// </summary>
    public void DispatchLayerNorm(
        GpuBuffer<float> input,
        GpuBuffer<float> gamma,
        GpuBuffer<float> beta,
        GpuBuffer<float> output,
        uint rows,
        uint cols,
        float eps = 1e-5f)
    {
        EnsureSharedMetalBuffer(input, nameof(input));
        EnsureSharedMetalBuffer(gamma, nameof(gamma));
        EnsureSharedMetalBuffer(beta, nameof(beta));
        EnsureSharedMetalBuffer(output, nameof(output));

        var pipeline = _psoLayerNormF32;
        if (pipeline == null || pipeline.IsDisposed)
        {
            pipeline = CompilePipeline(MetalKernelSources.LayerNormF32Msl, "layernorm_f32");
            _psoLayerNormF32 = pipeline;
        }
        Span<MetalBufferBinding> bindings =
        [
            new(ExtractMetalBufferHandle(input), 0, 0),
            new(ExtractMetalBufferHandle(gamma), 0, 1),
            new(ExtractMetalBufferHandle(beta), 0, 2),
            new(ExtractMetalBufferHandle(output), 0, 3)
        ];

        var p = new LayerNormParamsNative(rows, cols, eps);
        ReadOnlySpan<byte> paramBytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1));
        DispatchCompute(
            pipeline,
            MTLSize.Create1D(Math.Max(1u, rows)),
            MTLSize.Create1D(256),
            bindings,
            paramBytes,
            inlineConstantIndex: 4);
    }

    public void Synchronize()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_initialized) return;

        List<IntPtr> pending;
        lock (_ownedCommandBuffers)
        {
            if (_ownedCommandBuffers.Count == 0) return;
            pending = [.. _ownedCommandBuffers];
            _ownedCommandBuffers.Clear();
        }

        foreach (IntPtr cb in pending)
        {
            try
            {
                _runtime.WaitUntilCompleted(cb);
            }
            finally
            {
                _runtime.ReleaseObject(cb);
            }
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        try
        {
            Synchronize();
        }
        catch
        {
            // Ignore sync failures during teardown
        }

        _disposed = true;
        _initialized = false;

        _psoVectorAdd = null;
        _psoGemmF32 = null;
        _psoSoftmaxF32 = null;
        _psoLayerNormF32 = null;

        foreach (var kv in _pipelineCache)
        {
            kv.Value.Dispose();
        }
        _pipelineCache.Clear();

        CleanupHandles();
    }

    private void CleanupHandles()
    {
        if (_commandQueue != IntPtr.Zero)
        {
            _runtime.ReleaseObject(_commandQueue);
            _commandQueue = IntPtr.Zero;
        }
        if (_device != IntPtr.Zero)
        {
            _runtime.ReleaseObject(_device);
            _device = IntPtr.Zero;
        }
    }

    private void EnsureReady()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_initialized)
            throw new InvalidOperationException("MetalComputeEngine is not initialized. Call Initialize() first.");
    }

    private static void EnsureSharedMetalBuffer<T>(GpuBuffer<T> buffer, string paramName) where T : unmanaged
    {
        ArgumentNullException.ThrowIfNull(buffer, paramName);
        ObjectDisposedException.ThrowIf(buffer.IsDisposed, buffer);
        if (buffer.DeviceType != GpuDeviceType.AppleSiliconMetal)
            throw new ArgumentException($"Buffer must be allocated on AppleSiliconMetal (was {buffer.DeviceType}).", paramName);
    }

    /// <summary>
    /// Extracts the underlying native Objective-C <c>id&lt;MTLBuffer&gt;</c> handle from a shared Metal <see cref="GpuBuffer{T}"/>.
    /// Unlike <see cref="GpuBuffer{T}.DevicePointer"/> (which holds the CPU/GPU shared <c>contents</c> address),
    /// this handle is required for <c>setBuffer:offset:atIndex:</c> dispatches.
    /// </summary>
    public static IntPtr GetBufferHandle<T>(GpuBuffer<T> buffer) where T : unmanaged
    {
        EnsureSharedMetalBuffer(buffer, nameof(buffer));
        if (buffer.UnderlyingResource is MetalNativeHandleLease lease && lease.Handle != IntPtr.Zero)
            return lease.Handle;
        throw new InvalidOperationException("Metal buffer does not carry a valid native MTLBuffer handle.");
    }

    internal static IntPtr ExtractMetalBufferHandle<T>(GpuBuffer<T> buffer) where T : unmanaged
        => GetBufferHandle(buffer);

    [StructLayout(LayoutKind.Sequential)]
    private readonly record struct GemmParamsNative(uint M, uint N, uint K, float Alpha, float Beta);

    [StructLayout(LayoutKind.Sequential)]
    private readonly record struct SoftmaxParamsNative(uint Rows, uint Cols);

    [StructLayout(LayoutKind.Sequential)]
    private readonly record struct LayerNormParamsNative(uint Rows, uint Cols, float Eps);

    private sealed class MetalNativeHandleLease : IDisposable
    {
        private readonly IMetalRuntime _runtime;
        private IntPtr _handle;

        public IntPtr Handle => _handle;

        public MetalNativeHandleLease(IMetalRuntime runtime, IntPtr handle)
        {
            _runtime = runtime;
            _handle = handle;
        }

        public void Dispose()
        {
            IntPtr h = System.Threading.Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                _runtime.ReleaseObject(h);
            }
        }
    }
}
