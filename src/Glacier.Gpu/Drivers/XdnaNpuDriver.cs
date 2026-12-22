// <copyright file="XdnaNpuDriver.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;

namespace Glacier.Gpu.Drivers;

/// <summary>
/// Stable ERT command completion states shared by AMD XRT and FastFlowLM v1.0.17 HRX/XRT runtimes
/// (<c>src/include/npu_utils/runtime_wait.hpp</c>).
/// </summary>
public enum ErtCmdState : int
{
    New = 1,
    Queued = 2,
    Running = 3,
    Completed = 4,
    Error = 5,
    Abort = 6,
    Submitted = 7,
    Timeout = 8,
    NoResponse = 9,
    SkError = 10,
    SkCrashed = 11,
    Max = 12
}

/// <summary>
/// XRT Buffer Object DMA synchronization direction (<c>enum xclBOSyncDirection</c>).
/// </summary>
public enum XrtBoSyncDirection : int
{
    ToDevice = 0,
    FromDevice = 1,
    GmioToAie = 2,
    AieToGmio = 3
}

/// <summary>
/// Linux <c>amdxdna</c> kernel driver <c>DRM_IOCTL_AMDXDNA_GET_INFO</c> query parameter IDs
/// (<c>amdxdna_accel.h</c>).
/// </summary>
public enum AmdXdnaGetParam : uint
{
    QueryAieStatus = 0,
    QueryAieMetadata = 1,
    QueryAieVersion = 2,
    QueryClockMetadata = 3,
    QuerySensors = 4,
    QueryHwContexts = 5,
    ReadAieMem = 6,
    ReadAieReg = 7,
    QueryFirmwareVersion = 8,
    GetPowerMode = 9,
    QueryTelemetry = 10,
    GetForcePreemptState = 11
}

/// <summary>
/// Linux <c>amdxdna</c> NPU power management modes (<c>enum amdxdna_power_mode_type</c>).
/// </summary>
public enum AmdXdnaPowerMode : byte
{
    Default = 0,
    Low = 1,
    Medium = 2,
    High = 3,
    Turbo = 4
}

/// <summary>
/// XRT runtime library version components from <c>xrtVersion*</c> C exports.
/// </summary>
public readonly record struct XrtVersionInfo(
    uint Major,
    uint Minor,
    uint Patch,
    uint Build,
    uint Code,
    uint Feature)
{
    public override string ToString() => $"{Major}.{Minor}.{Patch}.{Build}";
}

/// <summary>
/// Blittable Linux <c>struct amdxdna_drm_get_info</c> (16 bytes).
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public struct AmdXdnaDrmGetInfo
{
    public uint Param;
    public uint BufferSize;
    public ulong Buffer;
}

/// <summary>
/// Blittable Linux <c>struct amdxdna_drm_query_aie_version</c> (8 bytes).
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public struct AmdXdnaAieVersion
{
    public uint Major;
    public uint Minor;
}

/// <summary>
/// Blittable Linux <c>struct amdxdna_drm_query_aie_tile_metadata</c> (16 bytes).
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public struct AmdXdnaAieTileMetadata
{
    public ushort RowCount;
    public ushort RowStart;
    public ushort DmaChannelCount;
    public ushort LockCount;
    public ushort EventRegCount;
    public ushort Pad0;
    public ushort Pad1;
    public ushort Pad2;
}

/// <summary>
/// Blittable Linux <c>struct amdxdna_drm_query_aie_metadata</c> (64 bytes).
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public struct AmdXdnaAieMetadata
{
    public uint ColSize;
    public ushort Cols;
    public ushort Rows;
    public AmdXdnaAieVersion Version;
    public AmdXdnaAieTileMetadata Core;
    public AmdXdnaAieTileMetadata Mem;
    public AmdXdnaAieTileMetadata Shim;
}

/// <summary>
/// Blittable Linux <c>struct amdxdna_drm_query_clock</c> (24 bytes).
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public unsafe struct AmdXdnaClock
{
    public fixed byte Name[16];
    public uint FreqMHz;
    public uint Pad;

    public string GetNameString()
    {
        fixed (byte* p = Name)
        {
            int len = 0;
            while (len < 16 && p[len] != 0)
                len++;
            return Encoding.ASCII.GetString(p, len);
        }
    }
}

/// <summary>
/// Blittable Linux <c>struct amdxdna_drm_query_clock_metadata</c> (48 bytes).
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public struct AmdXdnaClockMetadata
{
    public AmdXdnaClock MpNpuClock;
    public AmdXdnaClock HClock;
}

/// <summary>
/// Blittable Linux <c>struct amdxdna_drm_query_firmware_version</c> (16 bytes).
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public struct AmdXdnaFirmwareVersion
{
    public uint Major;
    public uint Minor;
    public uint Patch;
    public uint Build;

    public override string ToString() => $"{Major}.{Minor}.{Patch}.{Build}";
}

/// <summary>
/// Blittable Linux <c>struct amdxdna_drm_get_power_mode</c> (8 bytes).
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public unsafe struct AmdXdnaPowerModeInfo
{
    public byte PowerMode;
    public fixed byte Pad[7];
}

/// <summary>
/// Hardware telemetry queried directly from a Linux <c>/dev/accel/accelN</c> <c>amdxdna</c> DRM device.
/// </summary>
public sealed record XdnaLinuxAccelInfo(
    string DevicePath,
    AmdXdnaAieVersion AieVersion,
    ushort AieColumns,
    ushort AieRows,
    uint ColumnSizeBytes,
    AmdXdnaFirmwareVersion FirmwareVersion,
    uint MpNpuClockMHz,
    uint HClockMHz,
    AmdXdnaPowerMode PowerMode);

/// <summary>
/// Snapshot of native AMD XDNA / XDNA 2 NPU runtime readiness on the current host.
/// </summary>
public sealed record XdnaProbeSnapshot(
    bool IsXrtLibraryLoaded,
    bool IsDeviceAccessible,
    XrtVersionInfo? XrtVersion,
    XdnaLinuxAccelInfo? LinuxAccelInfo,
    string DiagnosticSummary);

/// <summary>
/// Native AOT-compatible bare-metal driver bindings for AMD XDNA / XDNA 2 NPUs (Ryzen AI AIE2P):
/// <list type="bullet">
///   <item><description>Xilinx Runtime (XRT) C API via <c>xrt_coreutil.dll</c> (Windows) and <c>libxrt_coreutil.so.2</c> (Linux).</description></item>
///   <item><description>Linux <c>amdxdna</c> DRM accel ioctl telemetry via <c>/dev/accel/accelN</c>.</description></item>
///   <item><description>FastFlowLM v1.0.17 ERT command-state validation and safe <c>xrtRunClose</c> lifecycle guards.</description></item>
/// </list>
/// All probing methods degrade gracefully without throwing when XRT or NPU hardware is absent.
/// </summary>
public static unsafe partial class XdnaNpuDriver
{
    private const string XrtLib = "xrt_coreutil.dll";
    private const string LibC = "libc";

    /// <summary>Linux DRM ioctl type character (<c>'d'</c> = 0x64).</summary>
    public const uint DRM_IOCTL_BASE = 0x64;

    /// <summary>Linux DRM driver-private command offset (<c>DRM_COMMAND_BASE</c> = 0x40).</summary>
    public const uint DRM_COMMAND_BASE = 0x40;

    /// <summary><c>DRM_AMDXDNA_GET_INFO</c> ioctl index (7).</summary>
    public const uint DRM_AMDXDNA_GET_INFO = 7;

    /// <summary>
    /// Exact Linux <c>DRM_IOCTL_AMDXDNA_GET_INFO</c> command code:
    /// <c>_IOWR('d', 0x40 + 7, sizeof(struct amdxdna_drm_get_info))</c> = <c>0xC0106447</c>.
    /// </summary>
    public static readonly uint DRM_IOCTL_AMDXDNA_GET_INFO = ComputeDrmIowr(
        DRM_COMMAND_BASE + DRM_AMDXDNA_GET_INFO,
        (uint)sizeof(AmdXdnaDrmGetInfo));

    /// <summary>Default XRT buffer object allocation flag (<c>XRT_BO_FLAGS_NONE</c>, <c>uint64_t xrtBufferFlags</c>).</summary>
    public const ulong XRT_BO_FLAGS_NONE = 0UL;

    /// <summary>Cacheable XRT buffer object flag (<c>XRT_BO_FLAGS_CACHEABLE</c>, <c>uint64_t xrtBufferFlags</c>).</summary>
    public const ulong XRT_BO_FLAGS_CACHEABLE = 1UL << 24;

    /// <summary>Host-only XRT buffer object flag (<c>XRT_BO_FLAGS_HOST_ONLY</c>, <c>uint64_t xrtBufferFlags</c>).</summary>
    public const ulong XRT_BO_FLAGS_HOST_ONLY = 1UL << 29;

    private static readonly Lazy<IntPtr> s_xrtHandle = new(() =>
    {
        NativeDriverResolver.EnsureRegistered();
        return NativeDriverResolver.TryLoadXrtLibrary(out IntPtr handle) ? handle : IntPtr.Zero;
    });

    private static readonly Lazy<bool> s_isAvailable = new(() =>
    {
        try
        {
            XdnaProbeSnapshot snap = Probe(deviceIndex: 0);
            return snap.IsDeviceAccessible;
        }
        catch
        {
            return false;
        }
    });

    static XdnaNpuDriver()
    {
        NativeDriverResolver.EnsureRegistered();
    }

    /// <summary>
    /// Computes the Linux x86_64/arm64 <c>DRM_IOWR(nr, size)</c> ioctl request code.
    /// </summary>
    public static uint ComputeDrmIowr(uint nr, uint size) =>
        (3u << 30) | ((size & 0x3FFFu) << 16) | (DRM_IOCTL_BASE << 8) | (nr & 0xFFu);

    /// <summary>
    /// Returns true if <c>xrt_coreutil.dll</c> / <c>libxrt_coreutil.so.2</c> can be loaded on this host.
    /// </summary>
    public static bool IsXrtLibraryLoaded() => s_xrtHandle.Value != IntPtr.Zero;

    /// <summary>
    /// Returns true if an AMD XDNA / XDNA 2 NPU device is accessible via XRT or Linux <c>/dev/accel/accel0</c>.
    /// Never throws when hardware or drivers are absent.
    /// </summary>
    public static bool IsAvailable() => s_isAvailable.Value;

    /// <summary>
    /// Returns the canonical FastFlowLM / XRT lowercase name for an <see cref="ErtCmdState"/>.
    /// </summary>
    public static string GetErtCmdStateName(ErtCmdState state) => state switch
    {
        ErtCmdState.New => "new",
        ErtCmdState.Queued => "queued",
        ErtCmdState.Running => "running",
        ErtCmdState.Completed => "completed",
        ErtCmdState.Error => "error",
        ErtCmdState.Abort => "abort",
        ErtCmdState.Submitted => "submitted",
        ErtCmdState.Timeout => "timeout",
        ErtCmdState.NoResponse => "noresponse",
        ErtCmdState.SkError => "skerror",
        ErtCmdState.SkCrashed => "skcrashed",
        ErtCmdState.Max => "max",
        _ => "unknown"
    };

    /// <summary>
    /// Returns true if the ERT command completed cleanly.
    /// </summary>
    public static bool IsTerminalSuccess(ErtCmdState state) => state == ErtCmdState.Completed;

    /// <summary>
    /// Returns true if the ERT command terminated in a failure state.
    /// </summary>
    public static bool IsTerminalError(ErtCmdState state) => state is
        ErtCmdState.Error or
        ErtCmdState.Abort or
        ErtCmdState.Timeout or
        ErtCmdState.NoResponse or
        ErtCmdState.SkError or
        ErtCmdState.SkCrashed;

    /// <summary>
    /// Enforces FastFlowLM v1.0.17's <c>xrt::run</c> lifetime safety invariant:
    /// an XRT run handle must NEVER be closed/destroyed while the command may still be in progress
    /// on the NPU (including <see cref="ErtCmdState.Timeout"/> or <see cref="ErtCmdState.NoResponse"/>),
    /// because destroying an in-flight <c>xrtRunHandle</c> triggers an XRT process abort.
    /// </summary>
    public static bool IsSafeToCloseRunHandle(ErtCmdState state) => state is
        ErtCmdState.Completed or
        ErtCmdState.Error or
        ErtCmdState.Abort or
        ErtCmdState.SkError or
        ErtCmdState.SkCrashed;

    /// <summary>
    /// Throws <see cref="InvalidOperationException"/> if <paramref name="state"/> is not <see cref="ErtCmdState.Completed"/>.
    /// </summary>
    public static void RequireCompleted(ErtCmdState state, string operation)
    {
        if (state == ErtCmdState.Completed)
            return;

        throw new InvalidOperationException(
            $"{operation} failed: ERT command ended in state {(int)state} ({GetErtCmdStateName(state)}).");
    }

    /// <summary>
    /// Throws <see cref="InvalidOperationException"/> if an XRT C API return code is non-zero.
    /// </summary>
    public static void Check(int status, string operation)
    {
        if (status != 0)
            throw new InvalidOperationException($"XRT API '{operation}' failed with error code {status}.");
    }

    /// <summary>
    /// Safely closes an XRT run handle only when <see cref="IsSafeToCloseRunHandle"/> permits it.
    /// Returns true if <c>xrtRunClose</c> succeeded; returns false (leaking the handle intentionally
    /// rather than aborting the process) if the command is still in flight or timed out.
    /// </summary>
    public static bool TryCloseRunSafely(IntPtr runHandle, ErtCmdState lastObservedState)
    {
        if (runHandle == IntPtr.Zero || !IsXrtLibraryLoaded())
            return false;

        if (!IsSafeToCloseRunHandle(lastObservedState))
            return false;

        try
        {
            return RunClose(runHandle) == 0;
        }
        catch
        {
            return false;
        }
    }

    /// <summary>
    /// Queries the XRT runtime version via <c>xrtVersion*</c> C exports if available.
    /// Uses dynamic export probing so older XRT builds degrade cleanly without throwing.
    /// </summary>
    public static bool TryGetVersion(out XrtVersionInfo version)
    {
        version = default;
        IntPtr handle = s_xrtHandle.Value;
        if (handle == IntPtr.Zero)
            return false;

        if (!NativeLibrary.TryGetExport(handle, "xrtVersionMajor", out _) ||
            !NativeLibrary.TryGetExport(handle, "xrtVersionMinor", out _))
        {
            return false;
        }

        try
        {
            uint major = VersionMajor();
            uint minor = VersionMinor();
            uint patch = NativeLibrary.TryGetExport(handle, "xrtVersionPatch", out _) ? VersionPatch() : 0u;
            uint build = NativeLibrary.TryGetExport(handle, "xrtVersionBuild", out _) ? VersionBuild() : 0u;
            uint code = NativeLibrary.TryGetExport(handle, "xrtVersionCode", out _) ? VersionCode() : ((major << 16) | minor);
            uint feature = NativeLibrary.TryGetExport(handle, "xrtVersionFeature", out _) ? VersionFeature() : 0u;

            version = new XrtVersionInfo(major, minor, patch, build, code, feature);
            return true;
        }
        catch
        {
            return false;
        }
    }

    /// <summary>
    /// Attempts to open an AMD XDNA NPU device by ordinal via <c>xrtDeviceOpen</c>.
    /// Caller owns closing a non-zero <paramref name="deviceHandle"/> via <see cref="DeviceClose"/>.
    /// </summary>
    public static bool TryOpenDevice(uint deviceIndex, out IntPtr deviceHandle)
    {
        deviceHandle = IntPtr.Zero;
        if (!IsXrtLibraryLoaded())
            return false;

        try
        {
            deviceHandle = DeviceOpen(deviceIndex);
            return deviceHandle != IntPtr.Zero;
        }
        catch
        {
            deviceHandle = IntPtr.Zero;
            return false;
        }
    }

    /// <summary>
    /// Opens an XRT device by PCIe Bus:Device.Function string (e.g. <c>"0000:67:00.1"</c>).
    /// </summary>
    public static IntPtr DeviceOpenByBdf(string bdf)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(bdf);
        byte[] utf8 = Encoding.UTF8.GetBytes(bdf + "\0");
        fixed (byte* pBdf = utf8)
        {
            return DeviceOpenByBDFNative(pBdf);
        }
    }

    /// <summary>
    /// Loads an <c>.xclbin</c> file onto an open XRT device handle.
    /// </summary>
    public static int DeviceLoadXclbinFile(IntPtr deviceHandle, string xclbinPath)
    {
        if (deviceHandle == IntPtr.Zero)
            throw new ArgumentException("Device handle must be non-zero.", nameof(deviceHandle));
        ArgumentException.ThrowIfNullOrWhiteSpace(xclbinPath);

        byte[] utf8 = Encoding.UTF8.GetBytes(xclbinPath + "\0");
        fixed (byte* pPath = utf8)
        {
            return DeviceLoadXclbinFileNative(deviceHandle, pPath);
        }
    }

    /// <summary>
    /// Parses a 16-byte RFC 4122 big-endian XRT <c>xuid_t</c> into a <see cref="Guid"/>.
    /// </summary>
    public static Guid ParseXrtUuid(ReadOnlySpan<byte> rawXuid)
    {
        if (rawXuid.Length != 16)
            throw new ArgumentException("XRT xuid_t must be exactly 16 bytes.", nameof(rawXuid));
        return new Guid(rawXuid, bigEndian: true);
    }

    /// <summary>
    /// Reads the 16-byte RFC 4122 big-endian UUID of the currently loaded xclbin on <paramref name="deviceHandle"/>.
    /// </summary>
    public static bool TryGetDeviceXclbinUuid(IntPtr deviceHandle, out Guid uuid)
    {
        uuid = Guid.Empty;
        if (deviceHandle == IntPtr.Zero || !IsXrtLibraryLoaded())
            return false;

        byte* raw = stackalloc byte[16];
        try
        {
            if (DeviceGetXclbinUUIDNative(deviceHandle, raw) != 0)
                return false;

            uuid = ParseXrtUuid(new ReadOnlySpan<byte>(raw, 16));
            return true;
        }
        catch
        {
            return false;
        }
    }

    /// <summary>
    /// Probes the current host for AMD XDNA / XDNA 2 NPU native driver readiness, combining
    /// XRT C API version + device-open checks with Linux <c>/dev/accel/accelN</c> ioctl telemetry when on Linux.
    /// </summary>
    public static XdnaProbeSnapshot Probe(uint deviceIndex = 0)
    {
        bool xrtLoaded = IsXrtLibraryLoaded();
        XrtVersionInfo? xrtVersion = TryGetVersion(out XrtVersionInfo ver) ? ver : null;

        bool xrtDeviceOpened = false;
        if (xrtLoaded && TryOpenDevice(deviceIndex, out IntPtr devHandle))
        {
            xrtDeviceOpened = true;
            try
            {
                _ = DeviceClose(devHandle);
            }
            catch
            {
                // Best-effort close on probe
            }
        }

        XdnaLinuxAccelInfo? linuxInfo = null;
        if (OperatingSystem.IsLinux())
        {
            string devPath = $"/dev/accel/accel{deviceIndex}";
            if (TryQueryLinuxAccelDevice(devPath, out XdnaLinuxAccelInfo queried))
                linuxInfo = queried;
        }

        bool accessible = xrtDeviceOpened || linuxInfo != null;
        string summary = BuildDiagnosticSummary(xrtLoaded, xrtDeviceOpened, xrtVersion, linuxInfo);
        return new XdnaProbeSnapshot(xrtLoaded, accessible, xrtVersion, linuxInfo, summary);
    }

    /// <summary>
    /// Queries a Linux <c>/dev/accel/accelN</c> <c>amdxdna</c> DRM device directly via
    /// <c>DRM_IOCTL_AMDXDNA_GET_INFO</c> without requiring XRT user-space wrappers.
    /// Always returns false on non-Linux operating systems.
    /// </summary>
    public static bool TryQueryLinuxAccelDevice(string accelDevicePath, out XdnaLinuxAccelInfo info)
    {
        info = null!;
        if (!OperatingSystem.IsLinux() || string.IsNullOrWhiteSpace(accelDevicePath) || !File.Exists(accelDevicePath))
            return false;

        const int O_RDWR = 2;
        const int O_CLOEXEC = 0x80000;

        byte[] pathBytes = Encoding.UTF8.GetBytes(accelDevicePath + "\0");
        int fd;
        fixed (byte* pPath = pathBytes)
        {
            fd = LinuxOpen(pPath, O_RDWR | O_CLOEXEC);
        }

        if (fd < 0)
            return false;

        try
        {
            AmdXdnaAieMetadata meta = default;
            bool hasMeta = TryLinuxGetInfo(fd, AmdXdnaGetParam.QueryAieMetadata, &meta, (uint)sizeof(AmdXdnaAieMetadata));

            AmdXdnaAieVersion aieVer = meta.Version;
            if (!hasMeta)
                _ = TryLinuxGetInfo(fd, AmdXdnaGetParam.QueryAieVersion, &aieVer, (uint)sizeof(AmdXdnaAieVersion));

            AmdXdnaFirmwareVersion fw = default;
            bool hasFw = TryLinuxGetInfo(fd, AmdXdnaGetParam.QueryFirmwareVersion, &fw, (uint)sizeof(AmdXdnaFirmwareVersion));

            AmdXdnaClockMetadata clocks = default;
            _ = TryLinuxGetInfo(fd, AmdXdnaGetParam.QueryClockMetadata, &clocks, (uint)sizeof(AmdXdnaClockMetadata));

            AmdXdnaPowerModeInfo power = default;
            _ = TryLinuxGetInfo(fd, AmdXdnaGetParam.GetPowerMode, &power, (uint)sizeof(AmdXdnaPowerModeInfo));

            if (!hasMeta && !hasFw && aieVer.Major == 0 && aieVer.Minor == 0)
                return false;

            info = new XdnaLinuxAccelInfo(
                DevicePath: accelDevicePath,
                AieVersion: aieVer,
                AieColumns: meta.Cols,
                AieRows: meta.Rows,
                ColumnSizeBytes: meta.ColSize,
                FirmwareVersion: fw,
                MpNpuClockMHz: clocks.MpNpuClock.FreqMHz,
                HClockMHz: clocks.HClock.FreqMHz,
                PowerMode: (AmdXdnaPowerMode)power.PowerMode);
            return true;
        }
        finally
        {
            _ = LinuxClose(fd);
        }
    }

    private static bool TryLinuxGetInfo(int fd, AmdXdnaGetParam param, void* buffer, uint bufferSize)
    {
        var req = new AmdXdnaDrmGetInfo
        {
            Param = (uint)param,
            BufferSize = bufferSize,
            Buffer = (ulong)(nuint)buffer
        };
        return LinuxIoctl(fd, DRM_IOCTL_AMDXDNA_GET_INFO, &req) == 0;
    }

    private static string BuildDiagnosticSummary(
        bool xrtLoaded,
        bool xrtDeviceOpened,
        XrtVersionInfo? xrtVersion,
        XdnaLinuxAccelInfo? linuxInfo)
    {
        var sb = new StringBuilder();
        sb.Append(xrtLoaded
            ? (xrtVersion.HasValue ? $"XRT {xrtVersion.Value}" : "XRT loaded")
            : "XRT absent");
        sb.Append(xrtDeviceOpened ? " (device0=open)" : " (device0=unavailable)");

        if (linuxInfo != null)
        {
            sb.Append($" | {linuxInfo.DevicePath} AIE {linuxInfo.AieVersion.Major}.{linuxInfo.AieVersion.Minor} ");
            sb.Append($"({linuxInfo.AieColumns}x{linuxInfo.AieRows} tiles, fw={linuxInfo.FirmwareVersion}, ");
            sb.Append($"mpnpu={linuxInfo.MpNpuClockMHz}MHz, hclk={linuxInfo.HClockMHz}MHz)");
        }

        return sb.ToString();
    }

    // =========================================================================
    // XRT C API P/Invoke (xrt_coreutil.dll / libxrt_coreutil.so.2)
    // =========================================================================

    [LibraryImport(XrtLib, EntryPoint = "xrtVersionCode")]
    public static partial uint VersionCode();

    [LibraryImport(XrtLib, EntryPoint = "xrtVersionMajor")]
    public static partial uint VersionMajor();

    [LibraryImport(XrtLib, EntryPoint = "xrtVersionMinor")]
    public static partial uint VersionMinor();

    [LibraryImport(XrtLib, EntryPoint = "xrtVersionPatch")]
    public static partial uint VersionPatch();

    [LibraryImport(XrtLib, EntryPoint = "xrtVersionBuild")]
    public static partial uint VersionBuild();

    [LibraryImport(XrtLib, EntryPoint = "xrtVersionFeature")]
    public static partial uint VersionFeature();

    [LibraryImport(XrtLib, EntryPoint = "xrtDeviceOpen")]
    public static partial IntPtr DeviceOpen(uint index);

    [LibraryImport(XrtLib, EntryPoint = "xrtDeviceOpenByBDF")]
    private static partial IntPtr DeviceOpenByBDFNative(byte* bdf);

    [LibraryImport(XrtLib, EntryPoint = "xrtDeviceClose")]
    public static partial int DeviceClose(IntPtr deviceHandle);

    [LibraryImport(XrtLib, EntryPoint = "xrtDeviceLoadXclbinFile")]
    private static partial int DeviceLoadXclbinFileNative(IntPtr deviceHandle, byte* xclbinPath);

    [LibraryImport(XrtLib, EntryPoint = "xrtDeviceGetXclbinUUID")]
    private static partial int DeviceGetXclbinUUIDNative(IntPtr deviceHandle, byte* uuidOut16);

    [LibraryImport(XrtLib, EntryPoint = "xrtBOAlloc")]
    public static partial IntPtr BoAlloc(IntPtr deviceHandle, nuint size, ulong flags, uint memoryGroup);

    [LibraryImport(XrtLib, EntryPoint = "xrtBOFree")]
    public static partial int BoFree(IntPtr boHandle);

    [LibraryImport(XrtLib, EntryPoint = "xrtBOSize")]
    public static partial nuint BoSize(IntPtr boHandle);

    [LibraryImport(XrtLib, EntryPoint = "xrtBOAddress")]
    public static partial ulong BoAddress(IntPtr boHandle);

    [LibraryImport(XrtLib, EntryPoint = "xrtBOMap")]
    public static partial IntPtr BoMap(IntPtr boHandle);

    [LibraryImport(XrtLib, EntryPoint = "xrtBOSync")]
    public static partial int BoSync(IntPtr boHandle, XrtBoSyncDirection direction, nuint size, nuint offset);

    [LibraryImport(XrtLib, EntryPoint = "xrtBORead")]
    public static partial int BoRead(IntPtr boHandle, void* dst, nuint size, nuint skip);

    [LibraryImport(XrtLib, EntryPoint = "xrtBOWrite")]
    public static partial int BoWrite(IntPtr boHandle, void* src, nuint size, nuint seek);

    [LibraryImport(XrtLib, EntryPoint = "xrtKernelClose")]
    public static partial int KernelClose(IntPtr kernelHandle);

    [LibraryImport(XrtLib, EntryPoint = "xrtRunOpen")]
    public static partial IntPtr RunOpen(IntPtr kernelHandle);

    [LibraryImport(XrtLib, EntryPoint = "xrtRunStart")]
    public static partial int RunStart(IntPtr runHandle);

    [LibraryImport(XrtLib, EntryPoint = "xrtRunWait")]
    public static partial ErtCmdState RunWait(IntPtr runHandle);

    [LibraryImport(XrtLib, EntryPoint = "xrtRunWaitFor")]
    public static partial ErtCmdState RunWaitFor(IntPtr runHandle, uint timeoutMs);

    [LibraryImport(XrtLib, EntryPoint = "xrtRunState")]
    public static partial ErtCmdState RunState(IntPtr runHandle);

    [LibraryImport(XrtLib, EntryPoint = "xrtRunClose")]
    public static partial int RunClose(IntPtr runHandle);

    // =========================================================================
    // Linux libc P/Invoke for /dev/accel/accelN ioctl probing
    // =========================================================================

    [LibraryImport(LibC, EntryPoint = "open", SetLastError = true)]
    private static partial int LinuxOpen(byte* pathname, int flags);

    [LibraryImport(LibC, EntryPoint = "close", SetLastError = true)]
    private static partial int LinuxClose(int fd);

    [LibraryImport(LibC, EntryPoint = "ioctl", SetLastError = true)]
    private static partial int LinuxIoctl(int fd, nuint request, void* argp);
}
