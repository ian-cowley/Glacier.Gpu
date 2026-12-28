using System;
using System.Diagnostics;
using System.Threading;
using Glacier.Gpu.Common;
using Glacier.Gpu.Compilation;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.RingBuffer;

namespace Glacier.Gpu.Engines;

/// <summary>
/// Hardware engine for NVIDIA GPUs (Blackwell, Hopper, Ada Lovelace, Ampere, Turing).
/// Bypasses CUDA runtime to execute raw SASS machine code and multi-slot persistent ring buffer workers on dedicated non-blocking streams.
/// </summary>
public sealed unsafe class NvidiaSassEngine : IGpuEngine
{
    private IntPtr _ctx;
    private int _device;
    private IntPtr _modAdd;
    private IntPtr _modFma;
    private IntPtr _modWorker;
    private IntPtr _modCoopStage;
    private IntPtr _modCoopMega;
    private IntPtr _fnVectorAdd;
    private IntPtr _fnVectorFma;
    private IntPtr _fnWorker;
    private IntPtr _fnCoopStage;
    private IntPtr _fnCoopMega;
    private IntPtr _workerStream;
    private PersistentRingBuffer? _ringBuffer;
    private IntPtr _hostTaskPtr;
    private IntPtr _devTaskPtr;
    private IntPtr _devSyncPtr;
    private GpuDeviceInfo? _deviceInfo;
    private bool _initialized;
    private bool _disposed;

    public GpuDeviceInfo DeviceInfo => _deviceInfo ?? throw new InvalidOperationException("Engine not initialized.");
    public bool IsInitialized => _initialized && !_disposed;
    public PersistentRingBuffer? RingBuffer => _ringBuffer;
    public IntPtr ContextHandle => _ctx;
    public int DeviceOrdinal => _device;

    /// <summary>
    /// Queries hardware L2 cache size, persisting L2 limit, max access-policy window, and cooperative-launch support.
    /// </summary>
    public CudaL2CacheInfo GetL2CacheInfo()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return CuDriver.GetL2CacheInfo(_device);
    }

    /// <summary>
    /// Configures a hardware-clamped persisting L2 access-policy window on <paramref name="stream"/>.
    /// Strictly enforces <c>windowBytes * hitRatio &lt;= MaxPersistingL2Bytes</c>.
    /// </summary>
    public L2PersistingWindowSpec ConfigureL2PersistingWindow(
        IntPtr stream,
        IntPtr basePtr,
        long requestedBytes,
        float requestedHitRatio = 1.0f,
        L2ClampMode clampMode = L2ClampMode.ScaleHitRatio,
        int missProp = CuDriver.CU_ACCESS_PROPERTY_STREAMING)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        CuDriver.CtxSetCurrent(_ctx);
        return CuDriver.ConfigureL2PersistingWindow(stream, basePtr, requestedBytes, _device, requestedHitRatio, clampMode, missProp);
    }

    /// <summary>
    /// Clears any persisting L2 access-policy window on <paramref name="stream"/> and optionally resets the context limit to 0.
    /// </summary>
    public void ResetL2PersistingWindow(IntPtr stream, bool resetContextLimit = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        CuDriver.CtxSetCurrent(_ctx);
        CuDriver.ResetL2PersistingWindow(stream, resetContextLimit);
    }

    /// <summary>
    /// Validates occupancy limits and launches a cooperative persistent megakernel on <paramref name="stream"/>.
    /// </summary>
    public CooperativeGridPlan LaunchCooperativeKernel(
        IntPtr kernelFunc,
        uint gridDimX, uint gridDimY, uint gridDimZ,
        uint blockDimX, uint blockDimY, uint blockDimZ,
        uint dynamicSharedMemBytes,
        IntPtr stream,
        IntPtr kernelParams)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        CuDriver.CtxSetCurrent(_ctx);
        return CudaCooperativeKernel.Launch(
            _device, kernelFunc,
            gridDimX, gridDimY, gridDimZ,
            blockDimX, blockDimY, blockDimZ,
            dynamicSharedMemBytes, stream, kernelParams);
    }

    /// <summary>
    /// Compiles and benchmarks the multi-stage cooperative persistent megakernel with hardware-clamped
    /// L2 persistence against separate eager <c>cuLaunchKernel</c> calls, verifying exact numerical parity.
    /// </summary>
    public (double coopUs, double eagerUs, double maxAbsErr, double cosSim, bool hasNonFinite, L2PersistingWindowSpec appliedL2)
        MeasureCooperativeMegakernelParity(int elementCount = 65_536, int layerCount = 8, int iterations = 200)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (elementCount <= 0) throw new ArgumentOutOfRangeException(nameof(elementCount));
        if (layerCount <= 0) throw new ArgumentOutOfRangeException(nameof(layerCount));
        if (iterations <= 0) throw new ArgumentOutOfRangeException(nameof(iterations));

        CuDriver.CtxSetCurrent(_ctx);
        EnsureCooperativeKernelsLoaded();

        int n = elementCount;
        int nLayers = layerCount;
        nuint vecBytes = (nuint)((long)n * sizeof(float));
        nuint weightBytes = (nuint)((long)nLayers * n * sizeof(float));

        float[] x0 = new float[n];
        float[] weights = new float[nLayers * n];
        float[] biases = new float[nLayers * n];
        for (int i = 0; i < n; i++)
        {
            x0[i] = ((i % 251) - 125) * 0.01f;
        }
        for (int l = 0; l < nLayers; l++)
        {
            for (int i = 0; i < n; i++)
            {
                int idx = l * n + i;
                weights[idx] = 0.85f + 0.15f * MathF.Sin(idx * 0.013f);
                biases[idx] = 0.05f * MathF.Cos(idx * 0.017f);
            }
        }

        // Exact CPU FP32 reference (cross-CTA coupled neighbor shift every layer).
        float[] srcRef = (float[])x0.Clone();
        float[] dstRef = new float[n];
        for (int l = 0; l < nLayers; l++)
        {
            int lOff = l * n;
            for (int i = 0; i < n; i++)
            {
                int next = i + 1;
                if (next >= n) next = 0;
                dstRef[i] = MathF.FusedMultiplyAdd(srcRef[next], weights[lOff + i], biases[lOff + i]);
            }
            (srcRef, dstRef) = (dstRef, srcRef);
        }

        IntPtr dA = IntPtr.Zero;
        IntPtr dB = IntPtr.Zero;
        IntPtr dW = IntPtr.Zero;
        IntPtr dBias = IntPtr.Zero;
        IntPtr dBar = IntPtr.Zero;
        IntPtr stream = IntPtr.Zero;
        bool l2Configured = false;

        try
        {
            CuDriver.Check(CuDriver.MemAlloc(out dA, vecBytes), "cuMemAlloc(dA)");
            CuDriver.Check(CuDriver.MemAlloc(out dB, vecBytes), "cuMemAlloc(dB)");
            CuDriver.Check(CuDriver.MemAlloc(out dW, weightBytes), "cuMemAlloc(dW)");
            CuDriver.Check(CuDriver.MemAlloc(out dBias, weightBytes), "cuMemAlloc(dBias)");
            CuDriver.Check(CuDriver.MemAlloc(out dBar, 8), "cuMemAlloc(dBar)");
            CuDriver.Check(CuDriver.StreamCreate(out stream, CuDriver.CU_STREAM_NON_BLOCKING), "cuStreamCreate");

            fixed (float* pX = x0, pW = weights, pBias = biases)
            {
                CuDriver.Check(CuDriver.MemcpyHtoD(dA, (IntPtr)pX, vecBytes), "cuMemcpyHtoD(x0)");
                CuDriver.Check(CuDriver.MemcpyHtoD(dW, (IntPtr)pW, weightBytes), "cuMemcpyHtoD(weights)");
                CuDriver.Check(CuDriver.MemcpyHtoD(dBias, (IntPtr)pBias, weightBytes), "cuMemcpyHtoD(biases)");
            }
            CuDriver.Check(CuDriver.MemsetD8(dBar, 0, 8), "cuMemsetD8(dBar)");

            L2PersistingWindowSpec l2Spec = CuDriver.ConfigureL2PersistingWindow(
                stream, dW, (long)weightBytes, _device, requestedHitRatio: 1.0f, clampMode: L2ClampMode.ScaleHitRatio);
            l2Configured = true;

            CooperativeGridPlan plan = CudaCooperativeKernel.CreateMaxResidentPlan(_device, _fnCoopMega, 256, 0);

            IntPtr bufA = dA;
            IntPtr bufB = dB;
            IntPtr wPtr = dW;
            IntPtr bPtr = dBias;
            IntPtr barPtr = dBar;
            uint uN = (uint)n;
            uint uLayers = (uint)nLayers;
            void** megaParams = stackalloc void*[7];
            megaParams[0] = &bufA;
            megaParams[1] = &bufB;
            megaParams[2] = &wPtr;
            megaParams[3] = &bPtr;
            megaParams[4] = &barPtr;
            megaParams[5] = &uN;
            megaParams[6] = &uLayers;

            // 1. Parity verification for single cooperative megakernel launch.
            CuDriver.Check(CuDriver.LaunchCooperativeKernel(
                _fnCoopMega, plan.GridDimX, 1, 1, plan.BlockDimX, 1, 1, 0, stream, (IntPtr)megaParams),
                "cuLaunchCooperativeKernel(parity)");
            CuDriver.Check(CuDriver.StreamSynchronize(stream), "cuStreamSynchronize(parity)");

            IntPtr resultDev = (nLayers & 1) == 0 ? dA : dB;
            float[] got = new float[n];
            fixed (float* pGot = got)
            {
                CuDriver.Check(CuDriver.MemcpyDtoH((IntPtr)pGot, resultDev, vecBytes), "cuMemcpyDtoH(got)");
            }

            bool hasNonFinite = false;
            double maxAbs = 0.0;
            double dot = 0.0;
            double nr = 0.0;
            double ng = 0.0;
            for (int i = 0; i < n; i++)
            {
                if (!float.IsFinite(got[i]) || !float.IsFinite(srcRef[i]))
                {
                    hasNonFinite = true;
                    continue;
                }
                double diff = Math.Abs((double)got[i] - srcRef[i]);
                if (diff > maxAbs) maxAbs = diff;
                dot += (double)srcRef[i] * got[i];
                nr += (double)srcRef[i] * srcRef[i];
                ng += (double)got[i] * got[i];
            }
            double cosSim = (nr > 0.0 && ng > 0.0) ? dot / Math.Sqrt(nr * ng) : 0.0;

            // 2. Timed GPU comparison: cooperative megakernel vs n_layers eager cuLaunchKernel calls.
            CuDriver.Check(CuDriver.EventCreate(out IntPtr evStart, CuDriver.CU_EVENT_DEFAULT), "cuEventCreate(start)");
            CuDriver.Check(CuDriver.EventCreate(out IntPtr evEnd, CuDriver.CU_EVENT_DEFAULT), "cuEventCreate(end)");
            try
            {
                // Warmup cooperative kernel.
                for (int i = 0; i < 10; i++)
                {
                    CuDriver.Check(CuDriver.LaunchCooperativeKernel(
                        _fnCoopMega, plan.GridDimX, 1, 1, plan.BlockDimX, 1, 1, 0, stream, (IntPtr)megaParams),
                        "cuLaunchCooperativeKernel(warmup)");
                }
                CuDriver.Check(CuDriver.StreamSynchronize(stream), "cuStreamSynchronize(coop warmup)");

                CuDriver.Check(CuDriver.EventRecord(evStart, stream), "cuEventRecord(start)");
                for (int i = 0; i < iterations; i++)
                {
                    CuDriver.Check(CuDriver.LaunchCooperativeKernel(
                        _fnCoopMega, plan.GridDimX, 1, 1, plan.BlockDimX, 1, 1, 0, stream, (IntPtr)megaParams),
                        "cuLaunchCooperativeKernel(bench)");
                }
                CuDriver.Check(CuDriver.EventRecord(evEnd, stream), "cuEventRecord(end)");
                CuDriver.Check(CuDriver.EventSynchronize(evEnd), "cuEventSynchronize(coop)");
                CuDriver.Check(CuDriver.EventElapsedTime(out float coopMs, evStart, evEnd), "cuEventElapsedTime(coop)");

                uint eagerGrid = (uint)Math.Min(Math.Max(1, (n + 255) / 256), plan.MaxResidentBlocks);
                void** stageParams = stackalloc void*[5];

                // Warmup eager sequence.
                for (int l = 0; l < nLayers; l++)
                {
                    IntPtr sPtr = (l & 1) == 0 ? dA : dB;
                    IntPtr tPtr = (l & 1) == 0 ? dB : dA;
                    IntPtr wl = dW + (nint)((long)l * n * sizeof(float));
                    IntPtr bl = dBias + (nint)((long)l * n * sizeof(float));
                    stageParams[0] = &sPtr;
                    stageParams[1] = &tPtr;
                    stageParams[2] = &wl;
                    stageParams[3] = &bl;
                    stageParams[4] = &uN;
                    CuDriver.Check(CuDriver.LaunchKernel(_fnCoopStage, eagerGrid, 1, 1, 256, 1, 1, 0, stream, (IntPtr)stageParams, IntPtr.Zero), "cuLaunchKernel(eager warmup)");
                }
                CuDriver.Check(CuDriver.StreamSynchronize(stream), "cuStreamSynchronize(eager warmup)");

                CuDriver.Check(CuDriver.EventRecord(evStart, stream), "cuEventRecord(eager start)");
                for (int i = 0; i < iterations; i++)
                {
                    for (int l = 0; l < nLayers; l++)
                    {
                        IntPtr sPtr = (l & 1) == 0 ? dA : dB;
                        IntPtr tPtr = (l & 1) == 0 ? dB : dA;
                        IntPtr wl = dW + (nint)((long)l * n * sizeof(float));
                        IntPtr bl = dBias + (nint)((long)l * n * sizeof(float));
                        stageParams[0] = &sPtr;
                        stageParams[1] = &tPtr;
                        stageParams[2] = &wl;
                        stageParams[3] = &bl;
                        stageParams[4] = &uN;
                        CuDriver.Check(
                            CuDriver.LaunchKernel(_fnCoopStage, eagerGrid, 1, 1, 256, 1, 1, 0, stream, (IntPtr)stageParams, IntPtr.Zero),
                            "cuLaunchKernel(eager bench)");
                    }
                }
                CuDriver.Check(CuDriver.EventRecord(evEnd, stream), "cuEventRecord(eager end)");
                CuDriver.Check(CuDriver.EventSynchronize(evEnd), "cuEventSynchronize(eager)");
                CuDriver.Check(CuDriver.EventElapsedTime(out float eagerMs, evStart, evEnd), "cuEventElapsedTime(eager)");

                double coopUs = (coopMs * 1000.0) / iterations;
                double eagerUs = (eagerMs * 1000.0) / iterations;
                return (coopUs, eagerUs, maxAbs, cosSim, hasNonFinite, l2Spec);
            }
            finally
            {
                CuDriver.EventDestroy(evEnd);
                CuDriver.EventDestroy(evStart);
            }
        }
        finally
        {
            if (stream != IntPtr.Zero)
            {
                if (l2Configured)
                {
                    CuDriver.ResetL2PersistingWindow(stream, resetContextLimit: true);
                }
                CuDriver.StreamDestroy(stream);
            }
            if (dBar != IntPtr.Zero) CuDriver.MemFree(dBar);
            if (dBias != IntPtr.Zero) CuDriver.MemFree(dBias);
            if (dW != IntPtr.Zero) CuDriver.MemFree(dW);
            if (dB != IntPtr.Zero) CuDriver.MemFree(dB);
            if (dA != IntPtr.Zero) CuDriver.MemFree(dA);
        }
    }

    private void EnsureCooperativeKernelsLoaded()
    {
        if (_fnCoopMega != IntPtr.Zero && _fnCoopStage != IntPtr.Zero)
            return;

        string arch = _deviceInfo?.Architecture ?? CuDriver.GetComputeCapability(_device);
        byte[] cubinStage = KernelCache.GetOrCompile(arch, "CooperativeSingleStage_v1", KernelSources.CooperativeSingleStagePtx);
        byte[] cubinMega = KernelCache.GetOrCompile(arch, "CooperativeChainedMegakernel_v2", KernelSources.CooperativeChainedMegakernelPtx);

        CuDriver.Check(CuDriver.ModuleLoadData(out _modCoopStage, cubinStage), "cuModuleLoadData(CooperativeSingleStage)");
        CuDriver.Check(CuDriver.ModuleGetFunction(out _fnCoopStage, _modCoopStage, "cooperative_stage_step"), "cuModuleGetFunction(cooperative_stage_step)");

        CuDriver.Check(CuDriver.ModuleLoadData(out _modCoopMega, cubinMega), "cuModuleLoadData(CooperativeChainedMegakernel)");
        CuDriver.Check(CuDriver.ModuleGetFunction(out _fnCoopMega, _modCoopMega, "cooperative_chained_megakernel"), "cuModuleGetFunction(cooperative_chained_megakernel)");
    }

    public void Initialize()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_initialized) return;

        if (!CuDriver.IsAvailable())
            throw new PlatformNotSupportedException("NVIDIA CUDA driver (nvcuda.dll / libcuda.so.1) is not available on this system.");

        CuDriver.Check(CuDriver.Init(0), "cuInit");
        CuDriver.Check(CuDriver.DeviceGetCount(out int count), "cuDeviceGetCount");
        if (count == 0)
            throw new InvalidOperationException("No CUDA-capable GPU devices found.");

        CuDriver.Check(CuDriver.DeviceGet(out int dev, 0), "cuDeviceGet");
        _device = dev;
        string devName = CuDriver.GetDeviceName(dev);
        string arch = CuDriver.GetComputeCapability(dev);
        int smCount = CuDriver.GetMultiprocessorCount(dev);
        CuDriver.Check(CuDriver.DeviceTotalMem(out nuint totalMem, dev), "cuDeviceTotalMem");
        CuDriver.DeviceGetAttribute(out int ccMajor, CuDriver.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        CuDriver.DeviceGetAttribute(out int ccMinor, CuDriver.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
        bool supportsDp4a = ccMajor > 6 || (ccMajor == 6 && ccMinor >= 1);

        _deviceInfo = new GpuDeviceInfo(
            DeviceName: devName,
            DeviceType: GpuDeviceType.NvidiaDiscrete,
            Architecture: arch,
            ComputeUnitsOrSms: smCount,
            TotalMemoryBytes: (long)totalMem,
            IsUnifiedMemory: false,
            SupportsPersistentRingBuffer: true,
            SupportsIntegerDotProduct: supportsDp4a,
            PreferDeviceLocalStaging: true
        );

        CuDriver.Check(CuDriver.CtxCreate(out _ctx, 0, dev), "cuCtxCreate");
        CuDriver.CtxSetCurrent(_ctx);

        // Load or JIT compile kernels
        byte[] cubinAdd = KernelCache.GetOrCompile(arch, "VectorAdd", KernelSources.VectorAddPtx);
        byte[] cubinFma = KernelCache.GetOrCompile(arch, "VectorFma", KernelSources.VectorFmaPtx);
        byte[] cubinWorker = KernelCache.GetOrCompile(arch, "PersistentWorker_v3", KernelSources.PersistentWorkerPtx);

        CuDriver.Check(CuDriver.ModuleLoadData(out _modAdd, cubinAdd), "cuModuleLoadData(VectorAdd)");
        CuDriver.Check(CuDriver.ModuleGetFunction(out _fnVectorAdd, _modAdd, "vector_add"), "cuModuleGetFunction(vector_add)");

        CuDriver.Check(CuDriver.ModuleLoadData(out _modFma, cubinFma), "cuModuleLoadData(VectorFma)");
        CuDriver.Check(CuDriver.ModuleGetFunction(out _fnVectorFma, _modFma, "vector_fma_benchmark"), "cuModuleGetFunction(vector_fma)");

        CuDriver.Check(CuDriver.ModuleLoadData(out _modWorker, cubinWorker), "cuModuleLoadData(PersistentWorker)");
        CuDriver.Check(CuDriver.ModuleGetFunction(out _fnWorker, _modWorker, "persistent_ring_worker"), "cuModuleGetFunction(persistent_worker)");

        _initialized = true;
    }

    /// <summary>
    /// Allocates host-pinned device-mapped memory block.
    /// </summary>
    public UnifiedMemoryBlock<T> AllocateUnifiedMemory<T>(int count) where T : unmanaged
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        CuDriver.CtxSetCurrent(_ctx);

        nuint bytes = (nuint)(count * sizeof(T));
        CuDriver.Check(CuDriver.MemHostAlloc(
            out IntPtr hostPtr,
            bytes,
            CuDriver.CU_MEMHOSTALLOC_DEVICEMAP | CuDriver.CU_MEMHOSTALLOC_PORTABLE),
            "cuMemHostAlloc");

        CuDriver.Check(CuDriver.MemHostGetDevicePointer(out IntPtr devPtr, hostPtr, 0), "cuMemHostGetDevicePointer");

        return new UnifiedMemoryBlock<T>(hostPtr, devPtr, count, p =>
        {
            if (_ctx != IntPtr.Zero) CuDriver.CtxSetCurrent(_ctx);
            CuDriver.MemFreeHost(p);
        });
    }

    /// <summary>
    /// Measures traditional OS driver kernel launch latency via cuLaunchKernel (nvcuda.dll) with zero heap allocations.
    /// </summary>
    public double MeasureTraditionalLaunchLatency(int iterations = 100_000)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        CuDriver.CtxSetCurrent(_ctx);
        int n = 1024;
        nuint bytes = (nuint)(n * sizeof(float));

        CuDriver.Check(CuDriver.MemAlloc(out IntPtr d_a, bytes), "cuMemAlloc");
        CuDriver.Check(CuDriver.MemAlloc(out IntPtr d_b, bytes), "cuMemAlloc");
        CuDriver.Check(CuDriver.MemAlloc(out IntPtr d_c, bytes), "cuMemAlloc");

        try
        {
            void** pParams = stackalloc void*[4];
            pParams[0] = &d_a;
            pParams[1] = &d_b;
            pParams[2] = &d_c;
            pParams[3] = &n;

            // Warmup
            CuDriver.Check(CuDriver.LaunchKernel(_fnVectorAdd, 4, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pParams, IntPtr.Zero), "cuLaunchKernel(warmup)");
            CuDriver.StreamSynchronize(IntPtr.Zero);

            var sw = Stopwatch.StartNew();
            for (int i = 0; i < iterations; i++)
            {
                CuDriver.LaunchKernel(_fnVectorAdd, 4, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pParams, IntPtr.Zero);
            }
            CuDriver.StreamSynchronize(IntPtr.Zero);
            sw.Stop();

            return sw.Elapsed.TotalMicroseconds / iterations;
        }
        finally
        {
            CuDriver.MemFree(d_a);
            CuDriver.MemFree(d_b);
            CuDriver.MemFree(d_c);
        }
    }

    /// <summary>
    /// Gets or initializes the multi-slot persistent ring buffer worker on a dedicated non-blocking CUDA stream.
    /// </summary>
    public PersistentRingBuffer GetOrCreateRingBuffer(int threadCount = 1024)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_ringBuffer != null && !_ringBuffer.IsDisposed)
            return _ringBuffer;

        CuDriver.CtxSetCurrent(_ctx);
        int maxThreads = CuDriver.GetMaxThreadsPerBlock(_device);
        int actualThreads = Math.Clamp(threadCount, 32, maxThreads);

        const int DefaultRingCapacity = 64;
        nuint taskBytes = (nuint)(sizeof(GpuWorkTask) * DefaultRingCapacity);
        try
        {
            CuDriver.Check(CuDriver.MemHostAlloc(
                out _hostTaskPtr,
                taskBytes,
                CuDriver.CU_MEMHOSTALLOC_DEVICEMAP | CuDriver.CU_MEMHOSTALLOC_PORTABLE),
                "cuMemHostAlloc");
            CuDriver.Check(CuDriver.MemHostGetDevicePointer(out _devTaskPtr, _hostTaskPtr, 0), "cuMemHostGetDevicePointer");
            CuDriver.Check(CuDriver.MemAlloc(out _devSyncPtr, 8), "cuMemAlloc(sync)");
            CuDriver.Check(CuDriver.MemsetD8(_devSyncPtr, 0, 8), "cuMemsetD8(sync)");
            CuDriver.Check(CuDriver.StreamCreate(out _workerStream, CuDriver.CU_STREAM_NON_BLOCKING), "cuStreamCreate(non-blocking)");

            _ringBuffer = new PersistentRingBuffer(
                _hostTaskPtr,
                _devTaskPtr,
                DefaultRingCapacity,
                shutdownAction: () =>
                {
                    if (_ctx != IntPtr.Zero && _workerStream != IntPtr.Zero)
                    {
                        CuDriver.CtxSetCurrent(_ctx);
                        CuDriver.StreamSynchronize(_workerStream);
                    }
                },
                disposeAction: () =>
                {
                    if (_ctx != IntPtr.Zero)
                    {
                        CuDriver.CtxSetCurrent(_ctx);
                        if (_workerStream != IntPtr.Zero)
                        {
                            CuDriver.StreamDestroy(_workerStream);
                            _workerStream = IntPtr.Zero;
                        }
                        if (_devSyncPtr != IntPtr.Zero)
                        {
                            CuDriver.MemFree(_devSyncPtr);
                            _devSyncPtr = IntPtr.Zero;
                        }
                        if (_hostTaskPtr != IntPtr.Zero)
                        {
                            CuDriver.MemFreeHost(_hostTaskPtr);
                            _hostTaskPtr = IntPtr.Zero;
                            _devTaskPtr = IntPtr.Zero;
                        }
                    }
                    _ringBuffer = null;
                });

            int smCount = Math.Max(1, _deviceInfo?.ComputeUnitsOrSms > 0
                ? _deviceInfo.ComputeUnitsOrSms
                : CuDriver.GetMultiprocessorCount(_device));
            IntPtr devTask = _devTaskPtr;
            uint ringMask = DefaultRingCapacity - 1;
            IntPtr devSync = _devSyncPtr;
            void** launchParams = stackalloc void*[3];
            launchParams[0] = &devTask;
            launchParams[1] = &ringMask;
            launchParams[2] = &devSync;

            CuDriver.Check(CuDriver.LaunchKernel(
                _fnWorker,
                (uint)smCount, 1, 1,
                (uint)actualThreads, 1, 1,
                0, _workerStream,
                (IntPtr)launchParams,
                IntPtr.Zero), "LaunchKernel(PersistentWorker)");

            // Flush WDDM command queue immediately so the persistent worker starts executing on the SM without blocking CPU
            CuDriver.StreamQuery(_workerStream);

            // Warmup Nop task to confirm worker kernel is live on the SM before timing
            _ringBuffer.SubmitAndWait(TaskOpCode.Nop, 0, 0, 0, 0, 0f, timeoutMs: 5000);
            return _ringBuffer;
        }
        catch
        {
            if (_ringBuffer != null)
            {
                _ringBuffer.Dispose();
            }
            else
            {
                if (_workerStream != IntPtr.Zero) { CuDriver.StreamDestroy(_workerStream); _workerStream = IntPtr.Zero; }
                if (_devSyncPtr != IntPtr.Zero) { CuDriver.MemFree(_devSyncPtr); _devSyncPtr = IntPtr.Zero; }
                if (_hostTaskPtr != IntPtr.Zero) { CuDriver.MemFreeHost(_hostTaskPtr); _hostTaskPtr = IntPtr.Zero; _devTaskPtr = IntPtr.Zero; }
            }
            throw;
        }
    }

    /// <summary>
    /// Measures genuine multi-slot PersistentRingBuffer Enqueue dispatch latency and SubmitAndWait round-trip latency across arbitrary vector sizes.
    /// </summary>
    public (double dispatchUs, double roundTripUs, bool verified, float sampleVal) MeasureRingBufferLatency(int iterations = 10_000, int elementCount = 256)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        CuDriver.CtxSetCurrent(_ctx);
        int n = Math.Max(1, elementCount);
        nuint bufferBytes = (nuint)(n * sizeof(float));

        CuDriver.Check(CuDriver.MemAlloc(out IntPtr d_a, bufferBytes), "cuMemAlloc");
        CuDriver.Check(CuDriver.MemAlloc(out IntPtr d_b, bufferBytes), "cuMemAlloc");
        CuDriver.Check(CuDriver.MemAlloc(out IntPtr d_c, bufferBytes), "cuMemAlloc");

        try
        {
            float[] initA = new float[n];
            float[] initB = new float[n];
            Array.Fill(initA, 10.0f);
            Array.Fill(initB, 20.0f);

            fixed (float* pA = initA, pB = initB)
            {
                CuDriver.Check(CuDriver.MemcpyHtoD(d_a, (IntPtr)pA, bufferBytes), "cuMemcpyHtoD(A)");
                CuDriver.Check(CuDriver.MemcpyHtoD(d_b, (IntPtr)pB, bufferBytes), "cuMemcpyHtoD(B)");
            }

            PersistentRingBuffer ring = GetOrCreateRingBuffer(1024);
            ulong bufA = (ulong)d_a;
            ulong bufB = (ulong)d_b;
            ulong bufC = (ulong)d_c;

            // 1. Genuine multi-slot Enqueue latency benchmark in burst batches of 32 slots
            int totalEnqueues = Math.Max(64, iterations);
            const int burstSize = 32;
            long enqueueTicks = 0;
            int dispatched = 0;
            while (dispatched < totalEnqueues)
            {
                int batch = Math.Min(burstSize, totalEnqueues - dispatched);
                long t0 = Stopwatch.GetTimestamp();
                for (int b = 0; b < batch; b++)
                {
                    ring.Enqueue(TaskOpCode.VectorAdd, (uint)n, bufA, bufB, bufC);
                }
                enqueueTicks += Stopwatch.GetTimestamp() - t0;
                dispatched += batch;

                // Drain in-flight burst before next timed burst so we measure pure fire-and-forget Enqueue latency
                ring.SubmitAndWait(TaskOpCode.Nop, 0, 0, 0, 0);
            }
            double dispatchUs = Stopwatch.GetElapsedTime(0, enqueueTicks).TotalMicroseconds / totalEnqueues;

            // 2. Genuine synchronous round-trip turnaround wrapping across all 64 slots
            int roundTripIters = Math.Clamp(iterations, 1, 5_000);
            var swRoundTrip = Stopwatch.StartNew();
            for (int i = 0; i < roundTripIters; i++)
            {
                ring.SubmitAndWait(TaskOpCode.VectorAdd, (uint)n, bufA, bufB, bufC);
            }
            swRoundTrip.Stop();
            double roundTripUs = swRoundTrip.Elapsed.TotalMicroseconds / roundTripIters;

            // 3. Verify VectorFma through PersistentRingBuffer: C = A * 2.0f + B = 10 * 2 + 20 = 40
            ring.SubmitAndWait(TaskOpCode.VectorFma, (uint)n, bufA, bufB, bufC, scalar: 2.0f);

            // Shut down persistent worker cleanly before synchronous cuMemcpyDtoH / cuMemFree
            // (cuMemFree implicitly synchronizes all active kernels in the CUDA context).
            ring.Dispose();

            float[] result = new float[n];
            fixed (float* pR = result)
            {
                CuDriver.Check(CuDriver.MemcpyDtoH((IntPtr)pR, d_c, bufferBytes), "cuMemcpyDtoH(C)");
            }

            float sampleVal = result[0];
            bool verified = Math.Abs(sampleVal - 40.0f) < 0.001f && Math.Abs(result[n - 1] - 40.0f) < 0.001f;
            if (n > 256)
            {
                verified = verified && Math.Abs(result[256] - 40.0f) < 0.001f && Math.Abs(result[n / 2] - 40.0f) < 0.001f;
            }

            return (dispatchUs, roundTripUs, verified, sampleVal);
        }
        finally
        {
            _ringBuffer?.Dispose();
            CuDriver.MemFree(d_a);
            CuDriver.MemFree(d_b);
            CuDriver.MemFree(d_c);
        }
    }

    /// <summary>
    /// Executes SASS FMA unrolled compute benchmark with zero heap allocations.
    /// </summary>
    public (double tflops, double latencyMs) BenchmarkFmaCompute(int N = 4_194_304, int loopCount = 200)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        CuDriver.CtxSetCurrent(_ctx);
        int n = N;
        int loops = loopCount;
        nuint bytes = (nuint)(n * sizeof(float));

        CuDriver.Check(CuDriver.MemAlloc(out IntPtr d_a, bytes), "cuMemAlloc");
        CuDriver.Check(CuDriver.MemAlloc(out IntPtr d_b, bytes), "cuMemAlloc");
        CuDriver.Check(CuDriver.MemAlloc(out IntPtr d_c, bytes), "cuMemAlloc");

        try
        {
            void** pParams = stackalloc void*[5];
            pParams[0] = &d_a;
            pParams[1] = &d_b;
            pParams[2] = &d_c;
            pParams[3] = &n;
            pParams[4] = &loops;

            uint gridX = (uint)((n + 255) / 256);

            // Warmup
            CuDriver.Check(CuDriver.LaunchKernel(_fnVectorFma, gridX, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pParams, IntPtr.Zero), "cuLaunchKernel(fma warmup)");
            CuDriver.StreamSynchronize(IntPtr.Zero);

            int iters = 20;
            var sw = Stopwatch.StartNew();
            for (int i = 0; i < iters; i++)
            {
                CuDriver.LaunchKernel(_fnVectorFma, gridX, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pParams, IntPtr.Zero);
            }
            CuDriver.StreamSynchronize(IntPtr.Zero);
            sw.Stop();

            double totalSecs = sw.Elapsed.TotalSeconds;
            double avgMs = sw.Elapsed.TotalMilliseconds / iters;
            double fmaOpsPerThread = (double)loops * 8.0 * 2.0;
            double totalFlops = (double)n * fmaOpsPerThread * iters;
            double tflops = (totalFlops / totalSecs) / 1e12;

            return (tflops, avgMs);
        }
        finally
        {
            CuDriver.MemFree(d_a);
            CuDriver.MemFree(d_b);
            CuDriver.MemFree(d_c);
        }
    }

    public void Synchronize()
    {
        if (_ctx != IntPtr.Zero && !_disposed)
        {
            CuDriver.CtxSetCurrent(_ctx);
            if (_ringBuffer != null && !_ringBuffer.IsDisposed)
            {
                CuDriver.StreamSynchronize(IntPtr.Zero);
            }
            else
            {
                CuDriver.CtxSynchronize();
            }
        }
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _initialized = false;
            _ringBuffer?.Dispose();
            _ringBuffer = null;

            if (_ctx != IntPtr.Zero)
            {
                CuDriver.CtxSetCurrent(_ctx);
                if (_workerStream != IntPtr.Zero)
                {
                    CuDriver.StreamDestroy(_workerStream);
                    _workerStream = IntPtr.Zero;
                }
                if (_devSyncPtr != IntPtr.Zero)
                {
                    CuDriver.MemFree(_devSyncPtr);
                    _devSyncPtr = IntPtr.Zero;
                }
                if (_hostTaskPtr != IntPtr.Zero)
                {
                    CuDriver.MemFreeHost(_hostTaskPtr);
                    _hostTaskPtr = IntPtr.Zero;
                    _devTaskPtr = IntPtr.Zero;
                }
                if (_modCoopMega != IntPtr.Zero)
                {
                    CuDriver.ModuleUnload(_modCoopMega);
                    _modCoopMega = IntPtr.Zero;
                    _fnCoopMega = IntPtr.Zero;
                }
                if (_modCoopStage != IntPtr.Zero)
                {
                    CuDriver.ModuleUnload(_modCoopStage);
                    _modCoopStage = IntPtr.Zero;
                    _fnCoopStage = IntPtr.Zero;
                }
                CuDriver.CtxDestroy(_ctx);
                _ctx = IntPtr.Zero;
            }
        }
    }
}
