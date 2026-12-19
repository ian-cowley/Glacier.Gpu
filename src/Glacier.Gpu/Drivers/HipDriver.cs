// <copyright file="HipDriver.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

using System;
using System.Buffers;
using System.Runtime.InteropServices;
using System.Text;

namespace Glacier.Gpu.Drivers;

/// <summary>
/// Direct P/Invoke bindings for the AMD ROCm / HIP Driver API (<c>amdhip64_7.dll</c> / <c>amdhip64_6.dll</c> / <c>amdhip64.dll</c> on Windows, <c>libamdhip64.so</c> on Linux).
/// Provides blittable Native AOT signatures for contexts, HSACO module loading, kernel dispatch, streams, events, device queries, and dynamic <c>hiprtc</c> probing.
/// </summary>
public static unsafe partial class HipDriver
{
    private const string HipLib = "amdhip64.dll";

    public const uint HIP_HOST_MALLOC_DEFAULT = 0x0;
    public const uint HIP_HOST_MALLOC_PORTABLE = 0x1;
    public const uint HIP_HOST_MALLOC_MAPPED = 0x2;
    public const uint HIP_HOST_MALLOC_WRITECOMBINED = 0x4;

    public const uint HIP_MEMHOSTALLOC_PORTABLE = HIP_HOST_MALLOC_PORTABLE;
    public const uint HIP_MEMHOSTALLOC_DEVICEMAP = HIP_HOST_MALLOC_MAPPED;
    public const uint HIP_MEMHOSTALLOC_WRITECOMBINED = HIP_HOST_MALLOC_WRITECOMBINED;

    public const uint HIP_STREAM_DEFAULT = 0x0;
    public const uint HIP_STREAM_NON_BLOCKING = 0x1;

    public const uint HIP_EVENT_DEFAULT = 0x0;
    public const uint HIP_EVENT_BLOCKING_SYNC = 0x1;
    public const uint HIP_EVENT_DISABLE_TIMING = 0x2;

    public const int HIP_MEMCPY_HOST_TO_HOST = 0;
    public const int HIP_MEMCPY_HOST_TO_DEVICE = 1;
    public const int HIP_MEMCPY_DEVICE_TO_HOST = 2;
    public const int HIP_MEMCPY_DEVICE_TO_DEVICE = 3;

    /// <summary>ROCm HIP device attribute: whether the device is an integrated APU (<c>hipDeviceAttributeIntegrated</c>).</summary>
    public const int HIP_DEVICE_ATTRIBUTE_INTEGRATED = 16;

    /// <summary>ROCm HIP device attribute: major compute capability (<c>hipDeviceAttributeComputeCapabilityMajor</c>).</summary>
    public const int HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 23;

    /// <summary>ROCm HIP device attribute: maximum threads per block (<c>hipDeviceAttributeMaxThreadsPerBlock</c>).</summary>
    public const int HIP_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 56;

    /// <summary>ROCm HIP device attribute: minor compute capability (<c>hipDeviceAttributeComputeCapabilityMinor</c>).</summary>
    public const int HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 61;

    /// <summary>ROCm HIP device attribute: number of multiprocessors / WGPs / CUs (<c>hipDeviceAttributeMultiprocessorCount</c>).</summary>
    public const int HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 63;

    /// <summary>ROCm HIP device attribute: hardware wave / warp size (32 on RDNA, 64 on CDNA) (<c>hipDeviceAttributeWarpSize</c>).</summary>
    public const int HIP_DEVICE_ATTRIBUTE_WARP_SIZE = 87;

    /// <summary>ROCm HIP device attribute: maximum shared memory per multiprocessor in bytes (<c>hipDeviceAttributeMaxSharedMemoryPerMultiprocessor</c>).</summary>
    public const int HIP_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR = 10002;

    /// <summary>Deprecated ROCm 5.x HIP device attribute slot previously used for numeric GCN arch (<c>hipDeviceAttributeUnused4</c>); returns non-zero on ROCm 6+/7+.</summary>
    public const int HIP_DEVICE_ATTRIBUTE_GCN_ARCH = 10003;

    /// <summary>Deprecated ROCm 5.x HIP device attribute slot previously used for GCN arch name (<c>hipDeviceAttributeUnused5</c>); use <see cref="TryGetGcnArchName"/> on ROCm 6+/7+.</summary>
    public const int HIP_DEVICE_ATTRIBUTE_GCN_ARCH_NAME = 10004;

    /// <summary>ROCm HIP device attribute: physical multiprocessor count (<c>hipDeviceAttributePhysicalMultiProcessorCount</c>).</summary>
    public const int HIP_DEVICE_ATTRIBUTE_PHYSICAL_MULTIPROCESSOR_COUNT = 10015;

    private static readonly Lazy<bool> _isAvailable = new(() =>
    {
        try
        {
            NativeDriverResolver.EnsureRegistered();
            if (!NativeDriverResolver.TryLoadHipLibrary(out _))
                return false;

            return Init(0) == 0 && GetDeviceCount(out int devCount) == 0 && devCount > 0;
        }
        catch
        {
            return false;
        }
    });

    private static readonly Lazy<IntPtr> _hipRtcHandle = new(TryLoadHipRtcLibrary);

    static HipDriver()
    {
        NativeDriverResolver.EnsureRegistered();
    }

    public static bool IsAvailable() => _isAvailable.Value;

    [LibraryImport(HipLib, EntryPoint = "hipInit")]
    public static partial int Init(uint flags);

    [LibraryImport(HipLib, EntryPoint = "hipDriverGetVersion")]
    public static partial int DriverGetVersion(out int driverVersion);

    [LibraryImport(HipLib, EntryPoint = "hipGetDeviceCount")]
    public static partial int GetDeviceCount(out int count);

    [LibraryImport(HipLib, EntryPoint = "hipDeviceGet")]
    public static partial int DeviceGet(out int device, int ordinal);

    [LibraryImport(HipLib, EntryPoint = "hipDeviceGetName")]
    public static partial int DeviceGetName(byte* name, int len, int dev);

    public static int DeviceGetName(byte[] name, int len, int dev)
    {
        ArgumentNullException.ThrowIfNull(name);
        ArgumentOutOfRangeException.ThrowIfNegative(len);
        int safeLen = Math.Min(len, name.Length);
        fixed (byte* pName = name)
        {
            return DeviceGetName(pName, safeLen, dev);
        }
    }

    [LibraryImport(HipLib, EntryPoint = "hipSetDevice")]
    public static partial int SetDevice(int device);

    [LibraryImport(HipLib, EntryPoint = "hipDeviceSynchronize")]
    public static partial int DeviceSynchronize();

    [LibraryImport(HipLib, EntryPoint = "hipDeviceGetAttribute")]
    public static partial int DeviceGetAttribute(out int pi, int attr, int device);

    [LibraryImport(HipLib, EntryPoint = "hipDeviceTotalMem")]
    public static partial int DeviceTotalMem(out nuint bytes, int device);

    [LibraryImport(HipLib, EntryPoint = "hipMemGetInfo")]
    public static partial int MemGetInfo(out nuint free, out nuint total);

    [LibraryImport(HipLib, EntryPoint = "hipCtxCreate")]
    public static partial int CtxCreate(out IntPtr pctx, uint flags, int dev);

    [LibraryImport(HipLib, EntryPoint = "hipCtxSetCurrent")]
    public static partial int CtxSetCurrent(IntPtr ctx);

    [LibraryImport(HipLib, EntryPoint = "hipCtxGetCurrent")]
    public static partial int CtxGetCurrent(out IntPtr pctx);

    [LibraryImport(HipLib, EntryPoint = "hipCtxDestroy")]
    public static partial int CtxDestroy(IntPtr ctx);

    /// <summary>
    /// Synchronizes the current HIP context. Note that Windows <c>amdhip64*.dll</c> returns
    /// <c>hipErrorNotSupported (801)</c> for <c>hipCtxSynchronize</c>; prefer <see cref="DeviceSynchronize"/> or <see cref="StreamSynchronize"/>.
    /// </summary>
    [LibraryImport(HipLib, EntryPoint = "hipCtxSynchronize")]
    public static partial int CtxSynchronize();

    [LibraryImport(HipLib, EntryPoint = "hipModuleLoadData")]
    public static partial int ModuleLoadData(out IntPtr module, void* image);

    public static int ModuleLoadData(out IntPtr module, byte[] image)
    {
        ArgumentNullException.ThrowIfNull(image);
        return ModuleLoadData(out module, (ReadOnlySpan<byte>)image);
    }

    public static int ModuleLoadData(out IntPtr module, ReadOnlySpan<byte> image)
    {
        if (image.IsEmpty)
            throw new ArgumentException("HSACO module image cannot be empty.", nameof(image));

        fixed (byte* pImage = image)
        {
            return ModuleLoadData(out module, pImage);
        }
    }

    [LibraryImport(HipLib, EntryPoint = "hipModuleUnload")]
    public static partial int ModuleUnload(IntPtr hmod);

    [LibraryImport(HipLib, EntryPoint = "hipModuleGetFunction")]
    public static partial int ModuleGetFunction(out IntPtr hfunc, IntPtr hmod, byte* name);

    public static int ModuleGetFunction(out IntPtr hfunc, IntPtr hmod, string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        int utf8Len = Encoding.UTF8.GetByteCount(name);
        byte[]? rented = null;
        Span<byte> utf8 = utf8Len < 256
            ? stackalloc byte[utf8Len + 1]
            : (rented = ArrayPool<byte>.Shared.Rent(utf8Len + 1));

        try
        {
            Encoding.UTF8.GetBytes(name, utf8[..utf8Len]);
            utf8[utf8Len] = 0;

            fixed (byte* pName = utf8)
            {
                return ModuleGetFunction(out hfunc, hmod, pName);
            }
        }
        finally
        {
            if (rented is not null)
                ArrayPool<byte>.Shared.Return(rented);
        }
    }

    [LibraryImport(HipLib, EntryPoint = "hipModuleLaunchKernel")]
    public static partial int ModuleLaunchKernel(
        IntPtr f,
        uint gridDimX, uint gridDimY, uint gridDimZ,
        uint blockDimX, uint blockDimY, uint blockDimZ,
        uint sharedMemBytes, IntPtr hStream,
        IntPtr kernelParams, IntPtr extra);

    public static int ModuleLaunchKernel(
        IntPtr f,
        uint gridDimX, uint gridDimY, uint gridDimZ,
        uint blockDimX, uint blockDimY, uint blockDimZ,
        uint sharedMemBytes, IntPtr hStream,
        IntPtr[] kernelParams)
    {
        ArgumentNullException.ThrowIfNull(kernelParams);
        return ModuleLaunchKernel(
            f, gridDimX, gridDimY, gridDimZ,
            blockDimX, blockDimY, blockDimZ,
            sharedMemBytes, hStream, (ReadOnlySpan<IntPtr>)kernelParams);
    }

    public static int ModuleLaunchKernel(
        IntPtr f,
        uint gridDimX, uint gridDimY, uint gridDimZ,
        uint blockDimX, uint blockDimY, uint blockDimZ,
        uint sharedMemBytes, IntPtr hStream,
        ReadOnlySpan<IntPtr> kernelParams)
    {
        fixed (IntPtr* pParams = kernelParams)
        {
            return ModuleLaunchKernel(
                f, gridDimX, gridDimY, gridDimZ,
                blockDimX, blockDimY, blockDimZ,
                sharedMemBytes, hStream, (IntPtr)pParams, IntPtr.Zero);
        }
    }

    [LibraryImport(HipLib, EntryPoint = "hipMalloc")]
    public static partial int Malloc(out IntPtr dptr, nuint size);

    [LibraryImport(HipLib, EntryPoint = "hipFree")]
    public static partial int Free(IntPtr dptr);

    [LibraryImport(HipLib, EntryPoint = "hipHostMalloc")]
    public static partial int HostMalloc(out IntPtr pptr, nuint size, uint flags);

    [LibraryImport(HipLib, EntryPoint = "hipHostFree")]
    public static partial int HostFree(IntPtr ptr);

    [LibraryImport(HipLib, EntryPoint = "hipHostGetDevicePointer")]
    public static partial int HostGetDevicePointer(out IntPtr devPtr, IntPtr hostPtr, uint flags);

    [LibraryImport(HipLib, EntryPoint = "hipMemcpy")]
    public static partial int Memcpy(IntPtr dst, IntPtr src, nuint size, int kind);

    [LibraryImport(HipLib, EntryPoint = "hipMemcpyHtoD")]
    public static partial int MemcpyHtoD(IntPtr dstDevice, IntPtr srcHost, nuint byteCount);

    [LibraryImport(HipLib, EntryPoint = "hipMemcpyDtoH")]
    public static partial int MemcpyDtoH(IntPtr dstHost, IntPtr srcDevice, nuint byteCount);

    [LibraryImport(HipLib, EntryPoint = "hipMemcpyDtoD")]
    public static partial int MemcpyDtoD(IntPtr dstDevice, IntPtr srcDevice, nuint byteCount);

    [LibraryImport(HipLib, EntryPoint = "hipMemcpyHtoDAsync")]
    public static partial int MemcpyHtoDAsync(IntPtr dstDevice, IntPtr srcHost, nuint byteCount, IntPtr hStream);

    [LibraryImport(HipLib, EntryPoint = "hipMemcpyDtoHAsync")]
    public static partial int MemcpyDtoHAsync(IntPtr dstHost, IntPtr srcDevice, nuint byteCount, IntPtr hStream);

    [LibraryImport(HipLib, EntryPoint = "hipMemcpyDtoDAsync")]
    public static partial int MemcpyDtoDAsync(IntPtr dstDevice, IntPtr srcDevice, nuint byteCount, IntPtr hStream);

    [LibraryImport(HipLib, EntryPoint = "hipMemsetD8")]
    public static partial int MemsetD8(IntPtr dstDevice, byte uc, nuint count);

    [LibraryImport(HipLib, EntryPoint = "hipMemsetD8Async")]
    public static partial int MemsetD8Async(IntPtr dstDevice, byte uc, nuint count, IntPtr hStream);

    [LibraryImport(HipLib, EntryPoint = "hipStreamCreate")]
    public static partial int StreamCreate(out IntPtr pStream);

    [LibraryImport(HipLib, EntryPoint = "hipStreamCreateWithFlags")]
    public static partial int StreamCreateWithFlags(out IntPtr phStream, uint flags);

    [LibraryImport(HipLib, EntryPoint = "hipStreamSynchronize")]
    public static partial int StreamSynchronize(IntPtr stream);

    [LibraryImport(HipLib, EntryPoint = "hipStreamQuery")]
    public static partial int StreamQuery(IntPtr stream);

    [LibraryImport(HipLib, EntryPoint = "hipStreamDestroy")]
    public static partial int StreamDestroy(IntPtr stream);

    [LibraryImport(HipLib, EntryPoint = "hipStreamWaitEvent")]
    public static partial int StreamWaitEvent(IntPtr hStream, IntPtr hEvent, uint flags = 0);

    [LibraryImport(HipLib, EntryPoint = "hipEventCreate")]
    public static partial int EventCreate(out IntPtr phEvent);

    [LibraryImport(HipLib, EntryPoint = "hipEventCreateWithFlags")]
    public static partial int EventCreateWithFlags(out IntPtr phEvent, uint flags);

    [LibraryImport(HipLib, EntryPoint = "hipEventRecord")]
    public static partial int EventRecord(IntPtr hEvent, IntPtr hStream);

    [LibraryImport(HipLib, EntryPoint = "hipEventSynchronize")]
    public static partial int EventSynchronize(IntPtr hEvent);

    [LibraryImport(HipLib, EntryPoint = "hipEventElapsedTime")]
    public static partial int EventElapsedTime(out float pMilliseconds, IntPtr hStart, IntPtr hEnd);

    [LibraryImport(HipLib, EntryPoint = "hipEventDestroy")]
    public static partial int EventDestroy(IntPtr hEvent);

    public static string GetDeviceName(int device)
    {
        byte* buf = stackalloc byte[256];
        NativeMemory.Clear(buf, 256);
        int res = DeviceGetName(buf, 256, device);
        Check(res, nameof(DeviceGetName));
        int len = 0;
        while (len < 256 && buf[len] != 0) len++;
        return Encoding.ASCII.GetString(buf, len);
    }

    public static int GetMultiprocessorCount(int device)
    {
        int res = DeviceGetAttribute(out int count, HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device);
        if (res == 0 && count > 0)
            return count;

        // Only fall back when the driver returns a non-zero status for hipDeviceAttributeMultiprocessorCount (63).
        byte* buf = stackalloc byte[256];
        NativeMemory.Clear(buf, 256);
        if (DeviceGetName(buf, 256, device) != 0)
            return 0;

        int len = 0;
        while (len < 256 && buf[len] != 0) len++;
        string name = Encoding.ASCII.GetString(buf, len).ToLowerInvariant();
        if (name.Contains("890m")) return 16;
        if (name.Contains("880m") || name.Contains("780m") || name.Contains("680m")) return 12;
        if (name.Contains("760m")) return 8;
        if (name.Contains("660m")) return 6;
        if (name.Contains("7900 xtx")) return 96;
        if (name.Contains("7900 xt")) return 84;
        if (name.Contains("7800")) return 60;
        if (name.Contains("7700")) return 54;
        if (name.Contains("7600")) return 32;
        if (name.Contains("6900") || name.Contains("6800")) return 72;
        return 0;
    }

    /// <summary>
    /// Queries hardware wavefront/warp width (32 on RDNA, 64 on CDNA) via <c>hipDeviceAttributeWarpSize</c> (87),
    /// falling back to <see cref="TryGetGcnArchName"/> if unavailable.
    /// </summary>
    public static int GetWarpSize(int device)
    {
        if (DeviceGetAttribute(out int warpSize, HIP_DEVICE_ATTRIBUTE_WARP_SIZE, device) == 0 &&
            (warpSize == 32 || warpSize == 64))
        {
            return warpSize;
        }

        string? gcnArch = TryGetGcnArchName(device);
        if (!string.IsNullOrEmpty(gcnArch))
        {
            if (gcnArch.StartsWith("gfx10", StringComparison.OrdinalIgnoreCase) ||
                gcnArch.StartsWith("gfx11", StringComparison.OrdinalIgnoreCase) ||
                gcnArch.StartsWith("gfx12", StringComparison.OrdinalIgnoreCase))
            {
                return 32;
            }

            if (gcnArch.StartsWith("gfx9", StringComparison.OrdinalIgnoreCase) ||
                gcnArch.StartsWith("gfx8", StringComparison.OrdinalIgnoreCase))
            {
                return 64;
            }
        }

        return 0;
    }

    /// <summary>
    /// Queries whether the specified device is an integrated APU sharing unified memory via <c>hipDeviceAttributeIntegrated</c> (16).
    /// </summary>
    public static bool IsIntegratedApu(int device)
    {
        return DeviceGetAttribute(out int integrated, HIP_DEVICE_ATTRIBUTE_INTEGRATED, device) == 0 && integrated != 0;
    }

    /// <summary>
    /// Probes the device's <c>gcnArchName</c> (e.g. <c>gfx1150</c>, <c>gfx942</c>, <c>gfx1200</c>) from <c>hipGetDevicePropertiesR0600</c> / <c>hipGetDeviceProperties</c>.
    /// </summary>
    public static string? TryGetGcnArchName(int device)
    {
        try
        {
            if (!NativeDriverResolver.TryLoadHipLibrary(out IntPtr lib) || lib == IntPtr.Zero)
                return null;

            if (!NativeLibrary.TryGetExport(lib, "hipGetDevicePropertiesR0600", out IntPtr fnPtr) &&
                !NativeLibrary.TryGetExport(lib, "hipGetDeviceProperties", out fnPtr))
            {
                return null;
            }

            const nuint propBufSize = 4096;
            byte* pProp = (byte*)NativeMemory.AlignedAlloc(propBufSize, 64);
            try
            {
                NativeMemory.Clear(pProp, propBufSize);
                var getProps = (delegate* unmanaged[Cdecl]<byte*, int, int>)fnPtr;
                if (getProps(pProp, device) != 0)
                    return null;

                // Skip char name[256] at offset 0 and scan for gcnArchName ("gfx...")
                for (int i = 256; i < (int)propBufSize - 6; i++)
                {
                    if (pProp[i] == (byte)'g' &&
                        pProp[i + 1] == (byte)'f' &&
                        pProp[i + 2] == (byte)'x' &&
                        IsHexByte(pProp[i + 3]))
                    {
                        int end = i + 3;
                        while (end < (int)propBufSize && pProp[end] != 0 && pProp[end] != (byte)':')
                        {
                            byte b = pProp[end];
                            if (!IsAlnumOrUnderscore(b))
                                break;
                            end++;
                        }

                        if (end > i + 3 && (end == (int)propBufSize || pProp[end] == 0 || pProp[end] == (byte)':'))
                        {
                            return Encoding.ASCII.GetString(pProp + i, end - i);
                        }
                    }
                }
            }
            finally
            {
                NativeMemory.AlignedFree(pProp);
            }
        }
        catch
        {
            // Fall back cleanly if property struct probe is unavailable
        }

        return null;
    }

    public static nuint GetTotalMemory(int device)
    {
        return DeviceTotalMem(out nuint mem, device) == 0 && mem > 0 ? mem : 0;
    }

    /// <summary>
    /// Safely probes whether the AMD HIP Runtime Compiler (<c>hiprtc</c>) shared library is installed on this host.
    /// Returns <see langword="false"/> without throwing when only the display driver (<c>amdhip64*.dll</c>) is present.
    /// </summary>
    public static bool IsHipRtcAvailable()
    {
        IntPtr lib = _hipRtcHandle.Value;
        return lib != IntPtr.Zero &&
               NativeLibrary.TryGetExport(lib, "hiprtcVersion", out _) &&
               NativeLibrary.TryGetExport(lib, "hiprtcCreateProgram", out _) &&
               NativeLibrary.TryGetExport(lib, "hiprtcCompileProgram", out _);
    }

    /// <summary>
    /// Queries the installed <c>hiprtc</c> version when available.
    /// </summary>
    public static bool TryGetHipRtcVersion(out int major, out int minor)
    {
        major = 0;
        minor = 0;
        IntPtr lib = _hipRtcHandle.Value;
        if (lib == IntPtr.Zero || !NativeLibrary.TryGetExport(lib, "hiprtcVersion", out IntPtr fnPtr))
            return false;

        int maj = 0;
        int min = 0;
        var getVersion = (delegate* unmanaged[Cdecl]<int*, int*, int>)fnPtr;
        if (getVersion(&maj, &min) != 0)
            return false;

        major = maj;
        minor = min;
        return true;
    }

    /// <summary>
    /// Attempts runtime HIP kernel compilation via <c>hiprtc</c> when the ROCm runtime compiler library is available.
    /// Returns <see langword="false"/> safely without throwing if <c>hiprtc</c> is absent or compilation fails.
    /// </summary>
    public static bool TryCompileWithHipRtc(string hipSource, string targetArch, out byte[] hsacoBytes, out string? compilerLog)
        => TryCompileWithHipRtcCore(hipSource, targetArch, forceCov5: false, out hsacoBytes, out compilerLog);

    /// <summary>
    /// Attempts runtime HIP kernel compilation via <c>hiprtc</c> targeting Code Object V5 (<c>-mcode-object-version=5</c>)
    /// for cross-compatibility with Windows <c>amdhip64_6/7.dll</c> and Linux ROCm runtimes.
    /// Falls back cleanly to default <c>hiprtc</c> flags if <c>-mcode-object-version=5</c> is rejected,
    /// and returns <see langword="false"/> without throwing when <c>hiprtc</c> is absent.
    /// </summary>
    public static bool TryCompileCov5WithHipRtc(string hipSource, string targetArch, out byte[] hsacoBytes, out string? compilerLog)
    {
        if (TryCompileWithHipRtcCore(hipSource, targetArch, forceCov5: true, out hsacoBytes, out compilerLog))
            return true;

        return TryCompileWithHipRtcCore(hipSource, targetArch, forceCov5: false, out hsacoBytes, out compilerLog);
    }

    private static bool TryCompileWithHipRtcCore(
        string hipSource,
        string targetArch,
        bool forceCov5,
        out byte[] hsacoBytes,
        out string? compilerLog)
    {
        ArgumentNullException.ThrowIfNull(hipSource);
        ArgumentException.ThrowIfNullOrWhiteSpace(targetArch);

        hsacoBytes = Array.Empty<byte>();
        compilerLog = null;

        IntPtr lib = _hipRtcHandle.Value;
        if (lib == IntPtr.Zero)
            return false;

        if (!NativeLibrary.TryGetExport(lib, "hiprtcCreateProgram", out IntPtr fnCreate) ||
            !NativeLibrary.TryGetExport(lib, "hiprtcCompileProgram", out IntPtr fnCompile) ||
            !NativeLibrary.TryGetExport(lib, "hiprtcGetCodeSize", out IntPtr fnCodeSize) ||
            !NativeLibrary.TryGetExport(lib, "hiprtcGetCode", out IntPtr fnCode) ||
            !NativeLibrary.TryGetExport(lib, "hiprtcGetProgramLogSize", out IntPtr fnLogSize) ||
            !NativeLibrary.TryGetExport(lib, "hiprtcGetProgramLog", out IntPtr fnLog) ||
            !NativeLibrary.TryGetExport(lib, "hiprtcDestroyProgram", out IntPtr fnDestroy))
        {
            return false;
        }

        var createProg = (delegate* unmanaged[Cdecl]<IntPtr*, byte*, byte*, int, IntPtr, IntPtr, int>)fnCreate;
        var compileProg = (delegate* unmanaged[Cdecl]<IntPtr, int, byte**, int>)fnCompile;
        var getCodeSize = (delegate* unmanaged[Cdecl]<IntPtr, nuint*, int>)fnCodeSize;
        var getCode = (delegate* unmanaged[Cdecl]<IntPtr, byte*, int>)fnCode;
        var getLogSize = (delegate* unmanaged[Cdecl]<IntPtr, nuint*, int>)fnLogSize;
        var getLog = (delegate* unmanaged[Cdecl]<IntPtr, byte*, int>)fnLog;
        var destroyProg = (delegate* unmanaged[Cdecl]<IntPtr*, int>)fnDestroy;

        byte[] srcBytes = ToNullTerminatedUtf8(hipSource);
        byte[] nameBytes = ToNullTerminatedUtf8("kernel.hip");
        byte[] archOpt = ToNullTerminatedUtf8($"--offload-arch={targetArch}");
        byte[] covOpt = ToNullTerminatedUtf8("-mcode-object-version=5");

        IntPtr prog = IntPtr.Zero;
        try
        {
            fixed (byte* pSrc = srcBytes)
            fixed (byte* pName = nameBytes)
            fixed (byte* pOpt = archOpt)
            fixed (byte* pCov = covOpt)
            {
                if (createProg(&prog, pSrc, pName, 0, IntPtr.Zero, IntPtr.Zero) != 0 || prog == IntPtr.Zero)
                    return false;

                byte** options = stackalloc byte*[2];
                options[0] = pOpt;
                options[1] = pCov;
                int compileRc = compileProg(prog, forceCov5 ? 2 : 1, options);

                nuint logSz = 0;
                if (getLogSize(prog, &logSz) == 0 && logSz > 1)
                {
                    byte[] logBuf = new byte[(int)logSz];
                    fixed (byte* pLog = logBuf)
                    {
                        if (getLog(prog, pLog) == 0)
                            compilerLog = Encoding.UTF8.GetString(logBuf).TrimEnd('\0');
                    }
                }

                if (compileRc != 0)
                    return false;

                nuint codeSz = 0;
                if (getCodeSize(prog, &codeSz) != 0 || codeSz == 0)
                    return false;

                byte[] codeBuf = new byte[(int)codeSz];
                fixed (byte* pCode = codeBuf)
                {
                    if (getCode(prog, pCode) != 0)
                        return false;
                }

                hsacoBytes = codeBuf;
                return true;
            }
        }
        finally
        {
            if (prog != IntPtr.Zero)
                destroyProg(&prog);
        }
    }

    private static IntPtr TryLoadHipRtcLibrary()
    {
        try
        {
            if (OperatingSystem.IsWindows())
            {
                var asm = typeof(HipDriver).Assembly;
                string[] candidates = ["hiprtc.dll", "hiprtc0700.dll", "hiprtc0600.dll", "hiprtc0507.dll", "amdhiprtc64.dll"];
                foreach (string name in candidates)
                {
                    if (NativeLibrary.TryLoad(name, asm, DllImportSearchPath.System32, out IntPtr handle) && handle != IntPtr.Zero)
                        return handle;
                }
            }
            else if (RuntimeInformation.IsOSPlatform(OSPlatform.Linux))
            {
                string[] candidates =
                [
                    "libhiprtc.so",
                    "libhiprtc.so.7",
                    "libhiprtc.so.6",
                    "/usr/lib64/libhiprtc.so",
                    "/usr/lib64/libhiprtc.so.7",
                    "/opt/rocm/lib/libhiprtc.so",
                    "/opt/rocm-7.2.0/lib/libhiprtc.so"
                ];
                foreach (string name in candidates)
                {
                    if (NativeLibrary.TryLoad(name, out IntPtr handle) && handle != IntPtr.Zero)
                        return handle;
                }
            }
        }
        catch
        {
            // hiprtc is optional; return Zero cleanly
        }

        return IntPtr.Zero;
    }

    private static byte[] ToNullTerminatedUtf8(string value)
    {
        int len = Encoding.UTF8.GetByteCount(value);
        byte[] buf = new byte[len + 1];
        Encoding.UTF8.GetBytes(value, buf.AsSpan(0, len));
        buf[len] = 0;
        return buf;
    }

    private static bool IsHexByte(byte b) =>
        (b >= (byte)'0' && b <= (byte)'9') ||
        (b >= (byte)'a' && b <= (byte)'f') ||
        (b >= (byte)'A' && b <= (byte)'F');

    private static bool IsAlnumOrUnderscore(byte b) =>
        (b >= (byte)'0' && b <= (byte)'9') ||
        (b >= (byte)'a' && b <= (byte)'z') ||
        (b >= (byte)'A' && b <= (byte)'Z') ||
        b == (byte)'_';

    public static void Check(int res, string op)
    {
        if (res != 0)
        {
            throw new InvalidOperationException($"AMD HIP Driver Error during '{op}': code {res}");
        }
    }
}
