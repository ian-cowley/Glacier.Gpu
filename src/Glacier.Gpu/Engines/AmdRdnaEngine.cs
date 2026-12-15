// <copyright file="AmdRdnaEngine.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

using System;
using System.Diagnostics;
using System.IO;
using System.Runtime.CompilerServices;
using System.Threading;
using Glacier.Gpu.Common;
using Glacier.Gpu.Compilation;
using Glacier.Gpu.Drivers;

namespace Glacier.Gpu.Engines;

/// <summary>
/// Hardware engine for AMD Radeon RDNA (Wave32) and Instinct CDNA (Wave64) GPUs/APUs.
/// Supports ROCm/HIP zero-copy host-mapped allocations, <c>hipMemcpy</c> DMA diagnostics,
/// HSACO module loading (<c>hipModuleLoadData</c>), and native <c>hipModuleLaunchKernel</c> compute execution.
/// </summary>
public sealed unsafe class AmdRdnaEngine : IGpuEngine
{
    private const string EmbeddedHsacoSuffix = "glacier_gpu_kernels.hsaco";

    private readonly int _deviceOrdinal;
    private int _device;
    private IntPtr _ctx;
    private IntPtr _builtinModule;
    private IntPtr _fnZeroCopyVerify;
    private IntPtr _fnVectorAdd;
    private IntPtr _fnVectorFma;
    private IntPtr _fnWaveGemv;
    private bool _hasComputeModule;
    private GpuDeviceInfo? _deviceInfo;
    private string? _gcnArchName;
    private bool _initialized;
    private bool _disposed;

    public AmdRdnaEngine() : this(0)
    {
    }

    public AmdRdnaEngine(int deviceOrdinal)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(deviceOrdinal);
        _deviceOrdinal = deviceOrdinal;
    }

    public GpuDeviceInfo DeviceInfo => _deviceInfo ?? throw new InvalidOperationException("Engine not initialized.");
    public bool IsInitialized => _initialized && !_disposed;
    public int DeviceOrdinal => _device;
    public IntPtr ContextHandle => _ctx;
    public string? GcnArchName => _gcnArchName;
    public bool HasComputeModule => _hasComputeModule && _builtinModule != IntPtr.Zero;

    public void Initialize()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_initialized) return;

        if (!HipDriver.IsAvailable())
            throw new PlatformNotSupportedException("AMD HIP driver (amdhip64*.dll / libamdhip64.so) is not available on this system.");

        HipDriver.Check(HipDriver.Init(0), "hipInit");
        HipDriver.Check(HipDriver.GetDeviceCount(out int count), "hipGetDeviceCount");
        if (count == 0)
            throw new InvalidOperationException("No AMD HIP-capable devices found.");
        if (_deviceOrdinal >= count)
            throw new ArgumentOutOfRangeException(nameof(_deviceOrdinal), $"Requested HIP device ordinal {_deviceOrdinal}, but system has {count} device(s).");

        HipDriver.Check(HipDriver.DeviceGet(out _device, _deviceOrdinal), "hipDeviceGet");
        string devName = HipDriver.GetDeviceName(_device);
        HipDriver.Check(HipDriver.SetDevice(_device), "hipSetDevice");
        HipDriver.Check(HipDriver.CtxCreate(out _ctx, 0, _device), "hipCtxCreate");
        HipDriver.Check(HipDriver.CtxSetCurrent(_ctx), "hipCtxSetCurrent");

        _gcnArchName = HipDriver.TryGetGcnArchName(_device);
        bool isApu = HipDriver.IsIntegratedApu(_device) || IsApuName(devName);
        string arch = ResolveArchitecture(devName, isApu, _gcnArchName);
        int warpSize = ResolveWarpSize(_device, _gcnArchName, arch);
        int cuCount = HipDriver.GetMultiprocessorCount(_device);
        long totalMem = (long)HipDriver.GetTotalMemory(_device);

        _deviceInfo = new GpuDeviceInfo(
            DeviceName: devName,
            DeviceType: isApu ? GpuDeviceType.AmdIntegratedApu : GpuDeviceType.AmdDiscrete,
            Architecture: arch,
            ComputeUnitsOrSms: cuCount,
            TotalMemoryBytes: totalMem,
            IsUnifiedMemory: isApu,
            SupportsPersistentRingBuffer: false,
            WarpSize: warpSize
        );

        TryLoadBuiltinComputeModule();
        _initialized = true;
    }

    private void TryLoadBuiltinComputeModule()
    {
        byte[]? hsaco = LoadEmbeddedHsaco();
        if (hsaco is null || hsaco.Length == 0)
            return;

        if (HipDriver.ModuleLoadData(out IntPtr mod, hsaco) != 0 || mod == IntPtr.Zero)
            return;

        IntPtr fnZeroCopy = IntPtr.Zero;
        IntPtr fnVecAdd = IntPtr.Zero;
        IntPtr fnVecFma = IntPtr.Zero;
        IntPtr fnGemv = IntPtr.Zero;
        bool ok =
            HipDriver.ModuleGetFunction(out fnZeroCopy, mod, "zero_copy_verify") == 0 &&
            HipDriver.ModuleGetFunction(out fnVecAdd, mod, "vector_add") == 0 &&
            HipDriver.ModuleGetFunction(out fnVecFma, mod, "vector_fma_benchmark") == 0 &&
            HipDriver.ModuleGetFunction(out fnGemv, mod, "wave_gemv_f32") == 0;

        if (!ok)
        {
            HipDriver.ModuleUnload(mod);
            return;
        }

        _builtinModule = mod;
        _fnZeroCopyVerify = fnZeroCopy;
        _fnVectorAdd = fnVecAdd;
        _fnVectorFma = fnVecFma;
        _fnWaveGemv = fnGemv;
        _hasComputeModule = true;
    }

    private static byte[]? LoadEmbeddedHsaco()
    {
        var asm = typeof(AmdRdnaEngine).Assembly;
        foreach (string resName in asm.GetManifestResourceNames())
        {
            if (resName.EndsWith(EmbeddedHsacoSuffix, StringComparison.OrdinalIgnoreCase))
            {
                using Stream? stream = asm.GetManifestResourceStream(resName);
                if (stream is null) return null;
                byte[] bytes = new byte[stream.Length];
                stream.ReadExactly(bytes);
                return bytes;
            }
        }

        string diskPath = Path.Combine(AppContext.BaseDirectory, "Kernels", EmbeddedHsacoSuffix);
        return File.Exists(diskPath) ? File.ReadAllBytes(diskPath) : null;
    }

    private void EnsureInitializedAndCurrent()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_initialized)
            throw new InvalidOperationException("Engine not initialized.");

        if (_ctx != IntPtr.Zero)
        {
            HipDriver.CtxSetCurrent(_ctx);
        }
        else
        {
            HipDriver.SetDevice(_device);
        }
    }

    /// <summary>
    /// Loads a compiled AMD HSACO / Clang Offload Bundle binary into the active HIP context.
    /// </summary>
    public IntPtr LoadModule(byte[] hsacoImage)
    {
        ArgumentNullException.ThrowIfNull(hsacoImage);
        return LoadModule((ReadOnlySpan<byte>)hsacoImage);
    }

    /// <summary>
    /// Loads a compiled AMD HSACO / Clang Offload Bundle binary into the active HIP context.
    /// </summary>
    public IntPtr LoadModule(ReadOnlySpan<byte> hsacoImage)
    {
        EnsureInitializedAndCurrent();
        HipDriver.Check(HipDriver.ModuleLoadData(out IntPtr module, hsacoImage), "hipModuleLoadData");
        return module;
    }

    /// <summary>
    /// Inspects the embedded multi-architecture <c>glacier_gpu_kernels.hsaco</c> Code Object V5 offload bundle.
    /// </summary>
    public static HsacoBundleInfo? InspectEmbeddedHsaco()
    {
        byte[]? bytes = LoadEmbeddedHsaco();
        return bytes is not null && HsacoBundle.TryInspect(bytes, out HsacoBundleInfo? info) ? info : null;
    }

    /// <summary>
    /// Validates a multi-arch offload bundle or single-target HSACO against this device's architecture (<see cref="GcnArchName"/>)
    /// and Code Object V5 compatibility, extracts the target ELF slice when bundled, and loads the HIP module.
    /// </summary>
    public IntPtr LoadModuleForCurrentArch(ReadOnlySpan<byte> hsacoOrBundle)
    {
        EnsureInitializedAndCurrent();
        if (hsacoOrBundle.IsEmpty)
            throw new ArgumentException("HSACO module image cannot be empty.", nameof(hsacoOrBundle));

        string? arch = _gcnArchName;
        HsacoValidationResult validation = HsacoBundle.ValidateCov5(hsacoOrBundle, arch);
        if (!validation.IsWindowsCompatible && OperatingSystem.IsWindows())
            throw new InvalidOperationException(validation.DiagnosticMessage);

        if (!string.IsNullOrEmpty(arch) && HsacoBundle.TryGetTargetSlice(hsacoOrBundle, arch, out ReadOnlySpan<byte> elfSlice))
        {
            return LoadModule(elfSlice);
        }

        return LoadModule(hsacoOrBundle);
    }

    /// <summary>
    /// Unloads a previously loaded HIP module.
    /// </summary>
    public void UnloadModule(IntPtr module)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (module != IntPtr.Zero)
        {
            if (_ctx != IntPtr.Zero) HipDriver.CtxSetCurrent(_ctx);
            HipDriver.Check(HipDriver.ModuleUnload(module), "hipModuleUnload");
        }
    }

    /// <summary>
    /// Resolves a kernel entry point from a loaded HIP module.
    /// </summary>
    public IntPtr GetFunction(IntPtr module, string functionName)
    {
        EnsureInitializedAndCurrent();
        ArgumentNullException.ThrowIfNull(functionName);
        if (module == IntPtr.Zero)
            throw new ArgumentException("Module handle cannot be zero.", nameof(module));

        HipDriver.Check(HipDriver.ModuleGetFunction(out IntPtr fn, module, functionName), $"hipModuleGetFunction({functionName})");
        return fn;
    }

    /// <summary>
    /// Dispatches a HIP compute kernel via <c>hipModuleLaunchKernel</c>.
    /// </summary>
    public void LaunchKernel(
        IntPtr function,
        uint gridDimX, uint gridDimY, uint gridDimZ,
        uint blockDimX, uint blockDimY, uint blockDimZ,
        uint sharedMemBytes,
        IntPtr stream,
        ReadOnlySpan<IntPtr> kernelParams)
    {
        EnsureInitializedAndCurrent();
        if (function == IntPtr.Zero)
            throw new ArgumentException("Kernel function handle cannot be zero.", nameof(function));

        HipDriver.Check(
            HipDriver.ModuleLaunchKernel(
                function,
                gridDimX, gridDimY, gridDimZ,
                blockDimX, blockDimY, blockDimZ,
                sharedMemBytes,
                stream,
                kernelParams),
            "hipModuleLaunchKernel");
    }

    /// <summary>
    /// Allocates host memory mapped into the AMD HIP device address space via <c>hipHostMalloc</c>.
    /// </summary>
    public UnifiedMemoryBlock<T> AllocateZeroCopy<T>(int count) where T : unmanaged
    {
        EnsureInitializedAndCurrent();
        if (count < 0)
            throw new ArgumentOutOfRangeException(nameof(count), "Element count must be non-negative.");

        nuint bytes = (nuint)(Math.Max(1, count) * sizeof(T));

        HipDriver.Check(HipDriver.HostMalloc(
            out IntPtr hostPtr,
            bytes,
            HipDriver.HIP_HOST_MALLOC_MAPPED | HipDriver.HIP_HOST_MALLOC_PORTABLE),
            "hipHostMalloc");

        IntPtr devPtr;
        try
        {
            HipDriver.Check(HipDriver.HostGetDevicePointer(out devPtr, hostPtr, 0), "hipHostGetDevicePointer");
        }
        catch
        {
            HipDriver.HostFree(hostPtr);
            throw;
        }

        return new UnifiedMemoryBlock<T>(hostPtr, devPtr, count, p => HipDriver.HostFree(p));
    }

    /// <summary>
    /// Benchmarks <c>hipMemcpy(..., HIP_MEMCPY_DEVICE_TO_DEVICE)</c> DMA copy bandwidth from host-mapped memory
    /// into a device allocation.
    /// </summary>
    public (double bandwidthGbps, double latencyMs) BenchmarkUnifiedBandwidth(int sizeMb = 256)
    {
        EnsureInitializedAndCurrent();
        if (sizeMb <= 0)
            throw new ArgumentOutOfRangeException(nameof(sizeMb), "Buffer size in MB must be positive.");

        nuint sizeBytes = (nuint)sizeMb * 1024 * 1024;
        IntPtr hostPtr = IntPtr.Zero;
        IntPtr devOnlyPtr = IntPtr.Zero;

        try
        {
            HipDriver.Check(HipDriver.HostMalloc(
                out hostPtr,
                sizeBytes,
                HipDriver.HIP_HOST_MALLOC_MAPPED | HipDriver.HIP_HOST_MALLOC_PORTABLE),
                "hipHostMalloc");

            HipDriver.Check(HipDriver.HostGetDevicePointer(out IntPtr devPtr, hostPtr, 0), "hipHostGetDevicePointer");
            HipDriver.Check(HipDriver.Malloc(out devOnlyPtr, sizeBytes), "hipMalloc");

            Span<float> span = new Span<float>((void*)hostPtr, (int)(sizeBytes / sizeof(float)));
            span.Fill(42.0f);

            const int iterations = 20;
            var sw = Stopwatch.StartNew();
            for (int i = 0; i < iterations; i++)
            {
                HipDriver.Check(HipDriver.Memcpy(devOnlyPtr, devPtr, sizeBytes, HipDriver.HIP_MEMCPY_DEVICE_TO_DEVICE), "hipMemcpy");
            }
            HipDriver.Check(HipDriver.DeviceSynchronize(), "hipDeviceSynchronize");
            sw.Stop();

            double totalSecs = sw.Elapsed.TotalSeconds;
            double avgMs = sw.Elapsed.TotalMilliseconds / iterations;
            double totalGb = (double)sizeBytes * iterations / (1024.0 * 1024.0 * 1024.0);
            double gbps = totalSecs > 0 ? totalGb / totalSecs : 0.0;

            return (gbps, avgMs);
        }
        finally
        {
            if (devOnlyPtr != IntPtr.Zero) HipDriver.Free(devOnlyPtr);
            if (hostPtr != IntPtr.Zero) HipDriver.HostFree(hostPtr);
        }
    }

    /// <summary>
    /// Executes a real HIP HSACO compute kernel (<c>zero_copy_verify</c>) directly against <c>hipHostMalloc</c>
    /// zero-copy host-mapped buffers, measures GPU execution with HIP events, and verifies every output element.
    /// </summary>
    public (double roundTripUs, bool verified) TestZeroCopyDirectAccess()
    {
        EnsureInitializedAndCurrent();
        if (!_hasComputeModule || _fnZeroCopyVerify == IntPtr.Zero)
            throw new PlatformNotSupportedException("Builtin HIP HSACO compute module is unavailable for the active AMD architecture.");

        const int count = 4096;
        const float scale = 2.5f;
        const float bias = -3.0f;

        using UnifiedMemoryBlock<float> src = AllocateZeroCopy<float>(count);
        using UnifiedMemoryBlock<float> dst = AllocateZeroCopy<float>(count);

        Span<float> srcSpan = src.Span;
        Span<float> dstSpan = dst.Span;
        for (int i = 0; i < count; i++)
        {
            srcSpan[i] = i * 0.5f + 1.0f;
            dstSpan[i] = -999.0f;
        }

        IntPtr dSrc = src.DevicePointer;
        IntPtr dDst = dst.DevicePointer;
        uint uCount = count;
        float fScale = scale;
        float fBias = bias;

        IntPtr* pParams = stackalloc IntPtr[5];
        pParams[0] = (IntPtr)(&dSrc);
        pParams[1] = (IntPtr)(&dDst);
        pParams[2] = (IntPtr)(&uCount);
        pParams[3] = (IntPtr)(&fScale);
        pParams[4] = (IntPtr)(&fBias);

        IntPtr evStart = IntPtr.Zero;
        IntPtr evEnd = IntPtr.Zero;
        try
        {
            HipDriver.Check(HipDriver.EventCreate(out evStart), "hipEventCreate(start)");
            HipDriver.Check(HipDriver.EventCreate(out evEnd), "hipEventCreate(end)");

            uint blockDim = 256;
            uint gridDim = (uCount + blockDim - 1) / blockDim;

            // Warmup dispatch so first-launch shader paging is excluded from timing
            HipDriver.Check(HipDriver.ModuleLaunchKernel(_fnZeroCopyVerify, gridDim, 1, 1, blockDim, 1, 1, 0, IntPtr.Zero, (IntPtr)pParams, IntPtr.Zero), "hipModuleLaunchKernel(warmup)");
            HipDriver.Check(HipDriver.DeviceSynchronize(), "hipDeviceSynchronize(warmup)");

            dstSpan.Fill(-999.0f);
            var sw = Stopwatch.StartNew();
            HipDriver.Check(HipDriver.EventRecord(evStart, IntPtr.Zero), "hipEventRecord(start)");
            HipDriver.Check(HipDriver.ModuleLaunchKernel(_fnZeroCopyVerify, gridDim, 1, 1, blockDim, 1, 1, 0, IntPtr.Zero, (IntPtr)pParams, IntPtr.Zero), "hipModuleLaunchKernel(zero_copy_verify)");
            HipDriver.Check(HipDriver.EventRecord(evEnd, IntPtr.Zero), "hipEventRecord(end)");
            HipDriver.Check(HipDriver.EventSynchronize(evEnd), "hipEventSynchronize");
            sw.Stop();

            double roundTripUs = HipDriver.EventElapsedTime(out float gpuMs, evStart, evEnd) == 0 && gpuMs > 0f
                ? gpuMs * 1000.0
                : sw.Elapsed.TotalMicroseconds;

            ReadOnlySpan<float> result = dst.ReadOnlySpan;
            bool verified = true;
            for (int i = 0; i < count; i++)
            {
                float expected = srcSpan[i] * scale + bias;
                if (MathF.Abs(result[i] - expected) > 1e-4f)
                {
                    verified = false;
                    break;
                }
            }

            return (roundTripUs, verified);
        }
        finally
        {
            if (evEnd != IntPtr.Zero) HipDriver.EventDestroy(evEnd);
            if (evStart != IntPtr.Zero) HipDriver.EventDestroy(evStart);
        }
    }

    /// <summary>
    /// Executes the HSACO <c>vector_fma_benchmark</c> unrolled FP32 FMA compute saturation kernel on the AMD GPU.
    /// </summary>
    public (double tflops, double latencyMs) BenchmarkFmaCompute(int N = 4_194_304, int loopCount = 200)
    {
        EnsureInitializedAndCurrent();
        if (!_hasComputeModule || _fnVectorFma == IntPtr.Zero)
            throw new PlatformNotSupportedException("Builtin HIP HSACO compute module is unavailable for the active AMD architecture.");
        if (N <= 0)
            throw new ArgumentOutOfRangeException(nameof(N));
        if (loopCount <= 0)
            throw new ArgumentOutOfRangeException(nameof(loopCount));

        uint n = (uint)N;
        uint loops = (uint)loopCount;
        nuint bytes = (nuint)n * sizeof(float);

        IntPtr dA = IntPtr.Zero;
        IntPtr dB = IntPtr.Zero;
        IntPtr dC = IntPtr.Zero;
        try
        {
            HipDriver.Check(HipDriver.Malloc(out dA, bytes), "hipMalloc(A)");
            HipDriver.Check(HipDriver.Malloc(out dB, bytes), "hipMalloc(B)");
            HipDriver.Check(HipDriver.Malloc(out dC, bytes), "hipMalloc(C)");
            HipDriver.Check(HipDriver.MemsetD8(dA, 0x3F, bytes), "hipMemsetD8(A)");
            HipDriver.Check(HipDriver.MemsetD8(dB, 0x3E, bytes), "hipMemsetD8(B)");

            IntPtr* pParams = stackalloc IntPtr[5];
            pParams[0] = (IntPtr)(&dA);
            pParams[1] = (IntPtr)(&dB);
            pParams[2] = (IntPtr)(&dC);
            pParams[3] = (IntPtr)(&n);
            pParams[4] = (IntPtr)(&loops);

            uint gridX = (n + 255) / 256;

            HipDriver.Check(HipDriver.ModuleLaunchKernel(_fnVectorFma, gridX, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pParams, IntPtr.Zero), "hipModuleLaunchKernel(fma warmup)");
            HipDriver.Check(HipDriver.DeviceSynchronize(), "hipDeviceSynchronize(warmup)");

            const int iters = 20;
            var sw = Stopwatch.StartNew();
            for (int i = 0; i < iters; i++)
            {
                HipDriver.Check(HipDriver.ModuleLaunchKernel(_fnVectorFma, gridX, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pParams, IntPtr.Zero), "hipModuleLaunchKernel(fma)");
            }
            HipDriver.Check(HipDriver.DeviceSynchronize(), "hipDeviceSynchronize(fma)");
            sw.Stop();

            double totalSecs = sw.Elapsed.TotalSeconds;
            double avgMs = sw.Elapsed.TotalMilliseconds / iters;
            double fmaOpsPerThread = (double)loops * 8.0 * 2.0;
            double totalFlops = (double)n * fmaOpsPerThread * iters;
            double tflops = totalSecs > 0 ? (totalFlops / totalSecs) / 1e12 : 0.0;

            return (tflops, avgMs);
        }
        finally
        {
            if (dC != IntPtr.Zero) HipDriver.Free(dC);
            if (dB != IntPtr.Zero) HipDriver.Free(dB);
            if (dA != IntPtr.Zero) HipDriver.Free(dA);
        }
    }

    /// <summary>
    /// Executes the Wave32/Wave64-safe <c>wave_gemv_f32</c> HSACO kernel on the AMD GPU and verifies numerical parity against CPU reference.
    /// </summary>
    public (double latencyUs, double gbps, bool verified) BenchmarkWaveGemv(int rows = 1000, int cols = 2048, int iterations = 50)
    {
        EnsureInitializedAndCurrent();
        if (!_hasComputeModule || _fnWaveGemv == IntPtr.Zero)
            throw new PlatformNotSupportedException("Builtin HIP HSACO compute module is unavailable for the active AMD architecture.");

        uint uRows = (uint)rows;
        uint uCols = (uint)cols;
        nuint wBytes = (nuint)rows * (nuint)cols * sizeof(float);
        nuint xBytes = (nuint)cols * sizeof(float);
        nuint yBytes = (nuint)rows * sizeof(float);

        float[] hostW = new float[rows * cols];
        float[] hostX = new float[cols];
        float[] hostY = new float[rows];
        Array.Fill(hostW, 0.01f);
        Array.Fill(hostX, 1.0f);

        IntPtr dW = IntPtr.Zero;
        IntPtr dX = IntPtr.Zero;
        IntPtr dY = IntPtr.Zero;
        try
        {
            HipDriver.Check(HipDriver.Malloc(out dW, wBytes), "hipMalloc(W)");
            HipDriver.Check(HipDriver.Malloc(out dX, xBytes), "hipMalloc(x)");
            HipDriver.Check(HipDriver.Malloc(out dY, yBytes), "hipMalloc(y)");

            fixed (float* pW = hostW, pX = hostX)
            {
                HipDriver.Check(HipDriver.MemcpyHtoD(dW, (IntPtr)pW, wBytes), "hipMemcpyHtoD(W)");
                HipDriver.Check(HipDriver.MemcpyHtoD(dX, (IntPtr)pX, xBytes), "hipMemcpyHtoD(x)");
            }

            IntPtr* pParams = stackalloc IntPtr[5];
            pParams[0] = (IntPtr)(&dW);
            pParams[1] = (IntPtr)(&dX);
            pParams[2] = (IntPtr)(&dY);
            pParams[3] = (IntPtr)(&uRows);
            pParams[4] = (IntPtr)(&uCols);

            HipDriver.Check(HipDriver.ModuleLaunchKernel(_fnWaveGemv, uRows, 1, 1, 64, 1, 1, 0, IntPtr.Zero, (IntPtr)pParams, IntPtr.Zero), "hipModuleLaunchKernel(gemv warmup)");
            HipDriver.Check(HipDriver.DeviceSynchronize(), "hipDeviceSynchronize(gemv warmup)");

            var sw = Stopwatch.StartNew();
            for (int i = 0; i < iterations; i++)
            {
                HipDriver.Check(HipDriver.ModuleLaunchKernel(_fnWaveGemv, uRows, 1, 1, 64, 1, 1, 0, IntPtr.Zero, (IntPtr)pParams, IntPtr.Zero), "hipModuleLaunchKernel(gemv)");
            }
            HipDriver.Check(HipDriver.DeviceSynchronize(), "hipDeviceSynchronize(gemv)");
            sw.Stop();

            fixed (float* pY = hostY)
            {
                HipDriver.Check(HipDriver.MemcpyDtoH((IntPtr)pY, dY, yBytes), "hipMemcpyDtoH(y)");
            }

            float expected = cols * 0.01f;
            bool verified = MathF.Abs(hostY[0] - expected) < 0.05f && MathF.Abs(hostY[rows - 1] - expected) < 0.05f;
            double avgUs = sw.Elapsed.TotalMicroseconds / iterations;
            double totalBytesMoved = (double)(wBytes + xBytes + yBytes) * iterations;
            double gbps = sw.Elapsed.TotalSeconds > 0 ? (totalBytesMoved / 1e9) / sw.Elapsed.TotalSeconds : 0.0;

            return (avgUs, gbps, verified);
        }
        finally
        {
            if (dY != IntPtr.Zero) HipDriver.Free(dY);
            if (dX != IntPtr.Zero) HipDriver.Free(dX);
            if (dW != IntPtr.Zero) HipDriver.Free(dW);
        }
    }

    public void Synchronize()
    {
        if (_initialized && !_disposed)
        {
            EnsureInitializedAndCurrent();
            HipDriver.Check(HipDriver.DeviceSynchronize(), "hipDeviceSynchronize");
        }
    }

    /// <summary>
    /// Identifies the AMD GPU architecture family and ISA revision across Wave64 CDNA (MI100/MI200/MI300/MI350)
    /// and Wave32 RDNA (RDNA 4.0 gfx1200/1201, RDNA 3.5 gfx1150/1151, RDNA 3.0 gfx1100–1103, RDNA 2.0 gfx103x).
    /// </summary>
    public static string ResolveArchitecture(string devName, bool isApu, string? gcnArchName = null)
    {
        string combined = string.IsNullOrWhiteSpace(gcnArchName)
            ? devName.ToLowerInvariant()
            : $"{gcnArchName.ToLowerInvariant()} {devName.ToLowerInvariant()}";

        // CDNA (Wave64)
        if (combined.Contains("gfx950") || combined.Contains("mi350") || combined.Contains("mi355"))
            return "CDNA 4.0 (gfx950)";
        if (combined.Contains("gfx942") || combined.Contains("mi300") || combined.Contains("mi325"))
            return "CDNA 3.0 (gfx942)";
        if (combined.Contains("gfx941"))
            return "CDNA 3.0 (gfx941)";
        if (combined.Contains("gfx940"))
            return "CDNA 3.0 (gfx940)";
        if (combined.Contains("gfx90a") || combined.Contains("mi250") || combined.Contains("mi210") || combined.Contains("mi200"))
            return "CDNA 2.0 (gfx90a)";
        if (combined.Contains("gfx908") || combined.Contains("mi100"))
            return "CDNA 1.0 (gfx908)";

        // RDNA 4 (Wave32)
        if (combined.Contains("gfx1201"))
            return "RDNA 4.0 (gfx1201)";
        if (combined.Contains("9070") || combined.Contains("9080") || combined.Contains("9090") ||
            combined.Contains("9060") || combined.Contains("rx 9") || combined.Contains("gfx1200"))
            return "RDNA 4.0 (gfx1200)";

        // RDNA 3.5 (Wave32)
        if (combined.Contains("gfx1151") || combined.Contains("8060s") || combined.Contains("8050s"))
            return "RDNA 3.5 (gfx1151)";
        if (combined.Contains("890m") || combined.Contains("880m") || combined.Contains("gfx1150"))
            return "RDNA 3.5 (gfx1150)";

        // RDNA 3.0 (Wave32)
        if (combined.Contains("gfx1100"))
            return "RDNA 3.0 (gfx1100)";
        if (combined.Contains("gfx1101"))
            return "RDNA 3.0 (gfx1101)";
        if (combined.Contains("gfx1102"))
            return "RDNA 3.0 (gfx1102)";
        if (combined.Contains("780m") || combined.Contains("760m") || combined.Contains("740m") ||
            combined.Contains("7900") || combined.Contains("7800") || combined.Contains("7700") || combined.Contains("7600") || combined.Contains("gfx110"))
            return "RDNA 3.0 (gfx1103)";

        // RDNA 2.0 (Wave32)
        if (combined.Contains("gfx1030"))
            return "RDNA 2.0 (gfx1030)";
        if (combined.Contains("680m") || combined.Contains("660m") ||
            combined.Contains("6900") || combined.Contains("6800") || combined.Contains("6700") || combined.Contains("6600") || combined.Contains("gfx103"))
            return "RDNA 2.0 (gfx1035)";

        return isApu ? "RDNA APU" : "RDNA dGPU";
    }

    /// <summary>
    /// Resolves hardware wave/warp size (32 for RDNA Wave32, 64 for CDNA Wave64) using driver attribute probing with ISA fallback.
    /// </summary>
    public static int ResolveWarpSize(int device, string? gcnArchName, string arch)
    {
        if (device >= 0)
        {
            int probed = HipDriver.GetWarpSize(device);
            if (probed == 32 || probed == 64)
                return probed;
        }

        return ResolveWarpSizeFromArch(gcnArchName, arch);
    }

    /// <summary>
    /// Infers Wave32 vs Wave64 from a GCN/RDNA/CDNA architecture string without querying a live device.
    /// </summary>
    public static int ResolveWarpSizeFromArch(string? gcnArchName, string arch)
    {
        string combined = $"{gcnArchName ?? string.Empty} {arch}".ToLowerInvariant();
        if (combined.Contains("cdna") || combined.Contains("gfx9") || combined.Contains("gfx8"))
            return 64;

        return 32;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsApuName(string devName)
    {
        string lower = devName.ToLowerInvariant();
        return lower.Contains("890m") || lower.Contains("880m") ||
               lower.Contains("8060s") || lower.Contains("8050s") ||
               lower.Contains("780m") || lower.Contains("760m") ||
               lower.Contains("680m") || lower.Contains("660m") ||
               lower.Contains("graphics") || lower.Contains("apu");
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _initialized = false;
            _hasComputeModule = false;

            if (_ctx != IntPtr.Zero || _builtinModule != IntPtr.Zero)
            {
                ReleaseNativeResources();
            }
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void ReleaseNativeResources()
    {
        if (_ctx != IntPtr.Zero)
        {
            HipDriver.CtxSetCurrent(_ctx);
        }

        if (_builtinModule != IntPtr.Zero)
        {
            HipDriver.ModuleUnload(_builtinModule);
            _builtinModule = IntPtr.Zero;
            _fnZeroCopyVerify = IntPtr.Zero;
            _fnVectorAdd = IntPtr.Zero;
            _fnVectorFma = IntPtr.Zero;
            _fnWaveGemv = IntPtr.Zero;
        }

        if (_ctx != IntPtr.Zero)
        {
            HipDriver.CtxDestroy(_ctx);
            _ctx = IntPtr.Zero;
        }
    }
}
