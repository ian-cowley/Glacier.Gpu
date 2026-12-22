using System;
using System.Runtime.InteropServices;
using Glacier.Gpu.Common;
using Glacier.Gpu.Drivers;
using Xunit;

namespace Glacier.Gpu.Tests;

public unsafe class XdnaNpuDriverTests
{
    [Fact]
    public void LinuxAmdXdnaAbiStructs_HaveExactKernelSizesAndOffsets()
    {
        // Verified directly against ROCm/FastFlowLM v1.0.17 src/include/npu_utils/amdxdna_accel.h
        Assert.Equal(16, sizeof(AmdXdnaDrmGetInfo));
        Assert.Equal(8, sizeof(AmdXdnaAieVersion));
        Assert.Equal(16, sizeof(AmdXdnaAieTileMetadata));
        Assert.Equal(64, sizeof(AmdXdnaAieMetadata));
        Assert.Equal(24, sizeof(AmdXdnaClock));
        Assert.Equal(48, sizeof(AmdXdnaClockMetadata));
        Assert.Equal(16, sizeof(AmdXdnaFirmwareVersion));
        Assert.Equal(8, sizeof(AmdXdnaPowerModeInfo));

        Assert.Equal((nint)0, Marshal.OffsetOf<AmdXdnaDrmGetInfo>(nameof(AmdXdnaDrmGetInfo.Param)));
        Assert.Equal((nint)4, Marshal.OffsetOf<AmdXdnaDrmGetInfo>(nameof(AmdXdnaDrmGetInfo.BufferSize)));
        Assert.Equal((nint)8, Marshal.OffsetOf<AmdXdnaDrmGetInfo>(nameof(AmdXdnaDrmGetInfo.Buffer)));

        Assert.Equal((nint)0, Marshal.OffsetOf<AmdXdnaAieMetadata>(nameof(AmdXdnaAieMetadata.ColSize)));
        Assert.Equal((nint)4, Marshal.OffsetOf<AmdXdnaAieMetadata>(nameof(AmdXdnaAieMetadata.Cols)));
        Assert.Equal((nint)6, Marshal.OffsetOf<AmdXdnaAieMetadata>(nameof(AmdXdnaAieMetadata.Rows)));
        Assert.Equal((nint)8, Marshal.OffsetOf<AmdXdnaAieMetadata>(nameof(AmdXdnaAieMetadata.Version)));
        Assert.Equal((nint)16, Marshal.OffsetOf<AmdXdnaAieMetadata>(nameof(AmdXdnaAieMetadata.Core)));
        Assert.Equal((nint)32, Marshal.OffsetOf<AmdXdnaAieMetadata>(nameof(AmdXdnaAieMetadata.Mem)));
        Assert.Equal((nint)48, Marshal.OffsetOf<AmdXdnaAieMetadata>(nameof(AmdXdnaAieMetadata.Shim)));

        Assert.Equal((nint)16, Marshal.OffsetOf<AmdXdnaClock>(nameof(AmdXdnaClock.FreqMHz)));
        Assert.Equal((nint)24, Marshal.OffsetOf<AmdXdnaClockMetadata>(nameof(AmdXdnaClockMetadata.HClock)));

        // _IOWR('d', 0x40 + 7, 16) = (3 << 30) | (16 << 16) | (0x64 << 8) | 0x47 = 0xC0106447
        Assert.Equal(0xC0106447u, XdnaNpuDriver.DRM_IOCTL_AMDXDNA_GET_INFO);
        Assert.Equal(GpuBackendKind.XdnaNpu, (GpuBackendKind)7);

        // Verify xrtBufferFlags is 64-bit ulong matching xrt/detail/xrt_mem.h
        Assert.Equal(typeof(ulong), XdnaNpuDriver.XRT_BO_FLAGS_NONE.GetType());
        Assert.Equal(1UL << 24, XdnaNpuDriver.XRT_BO_FLAGS_CACHEABLE);
        Assert.Equal(1UL << 29, XdnaNpuDriver.XRT_BO_FLAGS_HOST_ONLY);

        // Verify RFC 4122 big-endian xuid_t parsing (no mixed-endian byte swapping on bytes 0..7)
        byte[] rfc4122 =
        [
            0x01, 0x23, 0x45, 0x67,
            0x89, 0xAB,
            0xCD, 0xEF,
            0xFE, 0xDC,
            0xBA, 0x98, 0x76, 0x54, 0x32, 0x10
        ];
        Guid parsed = XdnaNpuDriver.ParseXrtUuid(rfc4122);
        Assert.Equal("01234567-89ab-cdef-fedc-ba9876543210", parsed.ToString("D"));
        Assert.Throws<ArgumentException>(() => XdnaNpuDriver.ParseXrtUuid(rfc4122.AsSpan(0, 8)));
    }

    [Fact]
    public void ErtCmdState_MatchesFastFlowLmRuntimeWaitAndEnforcesSafeCloseInvariant()
    {
        Assert.Equal(1, (int)ErtCmdState.New);
        Assert.Equal(2, (int)ErtCmdState.Queued);
        Assert.Equal(3, (int)ErtCmdState.Running);
        Assert.Equal(4, (int)ErtCmdState.Completed);
        Assert.Equal(5, (int)ErtCmdState.Error);
        Assert.Equal(6, (int)ErtCmdState.Abort);
        Assert.Equal(7, (int)ErtCmdState.Submitted);
        Assert.Equal(8, (int)ErtCmdState.Timeout);
        Assert.Equal(9, (int)ErtCmdState.NoResponse);
        Assert.Equal(10, (int)ErtCmdState.SkError);
        Assert.Equal(11, (int)ErtCmdState.SkCrashed);
        Assert.Equal(12, (int)ErtCmdState.Max);

        Assert.Equal("completed", XdnaNpuDriver.GetErtCmdStateName(ErtCmdState.Completed));
        Assert.Equal("timeout", XdnaNpuDriver.GetErtCmdStateName(ErtCmdState.Timeout));
        Assert.Equal("skcrashed", XdnaNpuDriver.GetErtCmdStateName(ErtCmdState.SkCrashed));
        Assert.Equal("unknown", XdnaNpuDriver.GetErtCmdStateName((ErtCmdState)999));

        Assert.True(XdnaNpuDriver.IsTerminalSuccess(ErtCmdState.Completed));
        Assert.False(XdnaNpuDriver.IsTerminalError(ErtCmdState.Completed));
        Assert.True(XdnaNpuDriver.IsTerminalError(ErtCmdState.Timeout));
        Assert.True(XdnaNpuDriver.IsTerminalError(ErtCmdState.Error));
        Assert.True(XdnaNpuDriver.IsTerminalError(ErtCmdState.SkCrashed));

        // FastFlowLM v1.0.17 critical safety rule: never close in-flight or timed-out handles
        Assert.True(XdnaNpuDriver.IsSafeToCloseRunHandle(ErtCmdState.Completed));
        Assert.True(XdnaNpuDriver.IsSafeToCloseRunHandle(ErtCmdState.Error));
        Assert.True(XdnaNpuDriver.IsSafeToCloseRunHandle(ErtCmdState.Abort));
        Assert.True(XdnaNpuDriver.IsSafeToCloseRunHandle(ErtCmdState.SkError));
        Assert.True(XdnaNpuDriver.IsSafeToCloseRunHandle(ErtCmdState.SkCrashed));

        Assert.False(XdnaNpuDriver.IsSafeToCloseRunHandle(ErtCmdState.New));
        Assert.False(XdnaNpuDriver.IsSafeToCloseRunHandle(ErtCmdState.Queued));
        Assert.False(XdnaNpuDriver.IsSafeToCloseRunHandle(ErtCmdState.Running));
        Assert.False(XdnaNpuDriver.IsSafeToCloseRunHandle(ErtCmdState.Submitted));
        Assert.False(XdnaNpuDriver.IsSafeToCloseRunHandle(ErtCmdState.Timeout));
        Assert.False(XdnaNpuDriver.IsSafeToCloseRunHandle(ErtCmdState.NoResponse));

        // Safe-close wrapper refuses non-terminal states even with a non-zero dummy handle
        Assert.False(XdnaNpuDriver.TryCloseRunSafely((IntPtr)0x1234, ErtCmdState.Timeout));
        Assert.False(XdnaNpuDriver.TryCloseRunSafely((IntPtr)0x1234, ErtCmdState.Running));
        Assert.False(XdnaNpuDriver.TryCloseRunSafely(IntPtr.Zero, ErtCmdState.Completed));

        XdnaNpuDriver.RequireCompleted(ErtCmdState.Completed, "test");
        XdnaNpuDriver.Check(0, "test");
        Assert.Throws<InvalidOperationException>(() => XdnaNpuDriver.RequireCompleted(ErtCmdState.Timeout, "runWait"));
        Assert.Throws<InvalidOperationException>(() => XdnaNpuDriver.Check(-22, "xrtDeviceOpen"));
    }

    [Fact]
    public void ArgumentValidation_AndGracefulDegradation_NeverThrowOnProbe()
    {
        Assert.Throws<ArgumentNullException>(() => XdnaNpuDriver.DeviceOpenByBdf(null!));
        Assert.Throws<ArgumentException>(() => XdnaNpuDriver.DeviceOpenByBdf("  "));
        Assert.Throws<ArgumentException>(() => XdnaNpuDriver.DeviceLoadXclbinFile(IntPtr.Zero, "test.xclbin"));
        Assert.Throws<ArgumentNullException>(() => XdnaNpuDriver.DeviceLoadXclbinFile((IntPtr)1, null!));
        Assert.False(XdnaNpuDriver.TryGetDeviceXclbinUuid(IntPtr.Zero, out _));

        // Probe must always return a clean snapshot even when XRT/NPU hardware is absent
        XdnaProbeSnapshot snapshot = XdnaNpuDriver.Probe();
        Assert.NotNull(snapshot);
        Assert.False(string.IsNullOrWhiteSpace(snapshot.DiagnosticSummary));
        Assert.Equal(XdnaNpuDriver.IsXrtLibraryLoaded(), snapshot.IsXrtLibraryLoaded);

        if (!OperatingSystem.IsLinux())
        {
            Assert.Null(snapshot.LinuxAccelInfo);
            Assert.False(XdnaNpuDriver.TryQueryLinuxAccelDevice("/dev/accel/accel0", out _));
        }

        // Verify clock ASCII name decoding helper
        AmdXdnaClock clock = default;
        clock.Name[0] = (byte)'M';
        clock.Name[1] = (byte)'P';
        clock.Name[2] = (byte)'N';
        clock.Name[3] = (byte)'P';
        clock.Name[4] = (byte)'U';
        clock.FreqMHz = 1800;
        Assert.Equal("MPNPU", clock.GetNameString());
    }

    [Fact]
    [Trait("Hardware", "Npu")]
    public void HardwareGated_Xdna2Npu_ProbesLiveXrtRuntimeAndDeviceWhenPresent()
    {
        XdnaProbeSnapshot snapshot = XdnaNpuDriver.Probe(deviceIndex: 0);
        if (!snapshot.IsXrtLibraryLoaded && snapshot.LinuxAccelInfo == null)
            return;

        if (snapshot.IsXrtLibraryLoaded)
        {
            // When xrt_coreutil.dll / libxrt_coreutil.so.2 is installed, version or device open must work cleanly
            if (snapshot.XrtVersion is { } ver)
            {
                Assert.True(ver.Major >= 2);
                Assert.False(string.IsNullOrWhiteSpace(ver.ToString()));
            }
        }

        if (snapshot.IsDeviceAccessible && snapshot.IsXrtLibraryLoaded)
        {
            Assert.True(XdnaNpuDriver.TryOpenDevice(0, out IntPtr handle));
            Assert.NotEqual(IntPtr.Zero, handle);
            try
            {
                // Querying UUID may return false if no xclbin is loaded yet, but must not throw
                _ = XdnaNpuDriver.TryGetDeviceXclbinUuid(handle, out _);
            }
            finally
            {
                Assert.Equal(0, XdnaNpuDriver.DeviceClose(handle));
            }
        }
    }
}
