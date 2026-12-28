using System;
using System.Runtime.InteropServices;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;
using Xunit;
using Xunit.Abstractions;

namespace Glacier.Gpu.Tests;

public sealed class L2PersistenceAndCooperativeTests
{
    private readonly ITestOutputHelper _output;

    public L2PersistenceAndCooperativeTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact]
    public void CuStreamAttrValue_MatchesCudaDriverAbiLayout()
    {
        Assert.Equal(64, Marshal.SizeOf<CuStreamAttrValue>());
        Assert.Equal(0, (int)Marshal.OffsetOf<CuAccessPolicyWindow>(nameof(CuAccessPolicyWindow.BasePtr)));
        Assert.Equal(8, (int)Marshal.OffsetOf<CuAccessPolicyWindow>(nameof(CuAccessPolicyWindow.NumBytes)));
        Assert.Equal(16, (int)Marshal.OffsetOf<CuAccessPolicyWindow>(nameof(CuAccessPolicyWindow.HitRatio)));
        Assert.Equal(20, (int)Marshal.OffsetOf<CuAccessPolicyWindow>(nameof(CuAccessPolicyWindow.HitProp)));
        Assert.Equal(24, (int)Marshal.OffsetOf<CuAccessPolicyWindow>(nameof(CuAccessPolicyWindow.MissProp)));
    }

    [Fact]
    public void ClampL2PersistingWindow_EnforcesAdaRtx4060BudgetAndPreventsThrash()
    {
        const long maxPersist22M = 22L * 1024 * 1024;
        const long maxWindow128M = 128L * 1024 * 1024;

        // Case 1: Fits inside 22 MiB (e.g. DFlash2-1L-Q4 = 20.26 MiB) -> full persistence, unclamped.
        long fitBytes = (long)(20.26 * 1024 * 1024);
        var fit = CuDriver.ClampL2PersistingWindow(fitBytes, maxPersist22M, maxWindow128M, 1.0f, L2ClampMode.ScaleHitRatio);
        Assert.True(fit.Enabled);
        Assert.False(fit.WasClamped);
        Assert.Equal(fitBytes, fit.WindowBytes);
        Assert.Equal(1.0f, fit.HitRatio);
        Assert.Equal(CuDriver.CU_ACCESS_PROPERTY_PERSISTING, fit.HitProp);
        Assert.Equal(CuDriver.CU_ACCESS_PROPERTY_STREAMING, fit.MissProp);
        Assert.True(fit.EffectivePersistingBytes <= maxPersist22M);

        // Case 2: Exceeds 22 MiB (e.g. DFlash2-2L-Q4 = 40.52 MiB) with ScaleHitRatio -> scales hitRatio down.
        long overBytes = (long)(40.52 * 1024 * 1024);
        var scaled = CuDriver.ClampL2PersistingWindow(overBytes, maxPersist22M, maxWindow128M, 1.0f, L2ClampMode.ScaleHitRatio);
        Assert.True(scaled.Enabled);
        Assert.True(scaled.WasClamped);
        Assert.Equal(overBytes, scaled.WindowBytes);
        Assert.True(scaled.HitRatio < 0.6f && scaled.HitRatio > 0.5f);
        Assert.True(scaled.EffectivePersistingBytes <= maxPersist22M);
        Assert.True(scaled.PersistReserveBytes <= maxPersist22M);

        // Case 3: Exceeds 22 MiB with TruncateWindow -> caps window to 22 MiB at hitRatio 1.0.
        var trunc = CuDriver.ClampL2PersistingWindow(overBytes, maxPersist22M, maxWindow128M, 1.0f, L2ClampMode.TruncateWindow);
        Assert.True(trunc.Enabled);
        Assert.True(trunc.WasClamped);
        Assert.Equal(maxPersist22M, trunc.WindowBytes);
        Assert.Equal(1.0f, trunc.HitRatio);
        Assert.True(trunc.EffectivePersistingBytes <= maxPersist22M);

        // Case 4: Exceeds maxAccessPolicyWindow (200 MiB > 128 MiB).
        long hugeBytes = 200L * 1024 * 1024;
        var huge = CuDriver.ClampL2PersistingWindow(hugeBytes, maxPersist22M, maxWindow128M, 1.0f, L2ClampMode.ScaleHitRatio);
        Assert.True(huge.Enabled);
        Assert.True(huge.WasClamped);
        Assert.Equal(maxWindow128M, huge.WindowBytes);
        Assert.True(huge.EffectivePersistingBytes <= maxPersist22M);

        // Case 5: Illegal missProp = PERSISTING is sanitized to STREAMING.
        var badMiss = CuDriver.ClampL2PersistingWindow(fitBytes, maxPersist22M, maxWindow128M, 1.0f, L2ClampMode.ScaleHitRatio, CuDriver.CU_ACCESS_PROPERTY_PERSISTING);
        Assert.Equal(CuDriver.CU_ACCESS_PROPERTY_STREAMING, badMiss.MissProp);

        // Case 6: Devices without persisting L2 (e.g. RTX 3060 Ampere) disable cleanly.
        var unsupported = CuDriver.ClampL2PersistingWindow(fitBytes, maxPersistingL2Bytes: 0, maxAccessPolicyWindowBytes: 0);
        Assert.False(unsupported.Enabled);
        Assert.Equal(0L, unsupported.PersistReserveBytes);
        Assert.Equal(0L, unsupported.WindowBytes);
    }

    [Fact]
    public void ValidateCooperativeGrid_RejectsOversubscriptionAndZeroDimensions()
    {
        var ok = CudaCooperativeKernel.ValidateCooperativeGrid(smCount: 24, maxBlocksPerSm: 3, gridDimX: 72, 1, 1, 256, 1, 1);
        Assert.Equal(72, ok.TotalBlocks);
        Assert.Equal(72, ok.MaxResidentBlocks);

        Assert.Throws<ArgumentOutOfRangeException>(() =>
            CudaCooperativeKernel.ValidateCooperativeGrid(24, 3, 73, 1, 1, 256, 1, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            CudaCooperativeKernel.ValidateCooperativeGrid(24, 3, 0, 1, 1, 256, 1, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            CudaCooperativeKernel.ValidateCooperativeGrid(0, 3, 1, 1, 1, 256, 1, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            CudaCooperativeKernel.ValidateCooperativeGrid(24, 0, 1, 1, 1, 256, 1, 1));
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void NvidiaSassEngine_L2PersistenceWindow_ClampsAboveMaxPersistOnHardware()
    {
        if (!CuDriver.IsAvailable()) return;

        using var engine = new NvidiaSassEngine();
        engine.Initialize();

        CudaL2CacheInfo info = engine.GetL2CacheInfo();
        _output.WriteLine($"Device={engine.DeviceInfo.DeviceName} L2={info.L2CacheBytes / 1048576.0:F2} MiB MaxPersist={info.MaxPersistingL2Bytes / 1048576.0:F2} MiB MaxWindow={info.MaxAccessPolicyWindowBytes / 1048576.0:F2} MiB Coop={info.SupportsCooperativeLaunch}");

        Assert.True(info.L2CacheBytes > 0);
        if (!info.SupportsPersistingL2) return;

        long requestedOver = info.MaxPersistingL2Bytes + (18L * 1024 * 1024);
        CuDriver.Check(CuDriver.MemAlloc(out IntPtr dBuf, (nuint)requestedOver), "cuMemAlloc");
        CuDriver.Check(CuDriver.StreamCreate(out IntPtr stream, CuDriver.CU_STREAM_NON_BLOCKING), "cuStreamCreate");
        try
        {
            var spec = engine.ConfigureL2PersistingWindow(stream, dBuf, requestedOver, requestedHitRatio: 1.0f, L2ClampMode.ScaleHitRatio);
            Assert.True(spec.Enabled);
            Assert.True(spec.WasClamped);
            Assert.True(spec.EffectivePersistingBytes <= info.MaxPersistingL2Bytes);

            CuDriver.Check(CuDriver.CtxGetLimit(out nuint limitVal, CuDriver.CU_LIMIT_PERSISTING_L2_CACHE_SIZE), "cuCtxGetLimit");
            Assert.True((long)limitVal <= info.MaxPersistingL2Bytes);

            CuDriver.Check(CuDriver.StreamGetAttribute(stream, CuDriver.CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, out CuStreamAttrValue gotAttr), "cuStreamGetAttribute");
            Assert.Equal((nuint)spec.WindowBytes, gotAttr.AccessPolicyWindow.NumBytes);
            Assert.Equal(CuDriver.CU_ACCESS_PROPERTY_PERSISTING, gotAttr.AccessPolicyWindow.HitProp);
            Assert.True((double)gotAttr.AccessPolicyWindow.NumBytes * gotAttr.AccessPolicyWindow.HitRatio <= info.MaxPersistingL2Bytes + 1.0);

            _output.WriteLine($"Applied clamped L2 window: {spec.WindowBytes / 1048576.0:F2} MiB @ hr={spec.HitRatio:F4} (reserve={limitVal / 1048576.0:F2} MiB <= {info.MaxPersistingL2Bytes / 1048576.0:F2} MiB)");

            engine.ResetL2PersistingWindow(stream, resetContextLimit: true);
            CuDriver.Check(CuDriver.CtxGetLimit(out nuint resetLimit, CuDriver.CU_LIMIT_PERSISTING_L2_CACHE_SIZE), "cuCtxGetLimit(reset)");
            Assert.Equal((nuint)0, resetLimit);
        }
        finally
        {
            CuDriver.StreamDestroy(stream);
            CuDriver.MemFree(dBuf);
        }
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void NvidiaSassEngine_CooperativePersistentMegakernel_MatchesCpuReferenceAndMeasuresLatency()
    {
        if (!CuDriver.IsAvailable()) return;

        using var engine = new NvidiaSassEngine();
        engine.Initialize();
        if (!engine.GetL2CacheInfo().SupportsCooperativeLaunch) return;

        var (coopUs, eagerUs, maxAbsErr, cosSim, hasNonFinite, appliedL2) =
            engine.MeasureCooperativeMegakernelParity(elementCount: 65_536, layerCount: 16, iterations: 200);

        _output.WriteLine($"Cooperative Megakernel (16 chained cross-CTA stages, 65K elems): coop={coopUs:F2} us | eager={eagerUs:F2} us | speedup={eagerUs / coopUs:F2}x | maxAbs={maxAbsErr:E2} | cosSim={cosSim:F8} | nonFin={hasNonFinite} | L2Persist={appliedL2.Enabled} ({appliedL2.PersistReserveBytes / 1048576.0:F2} MiB)");

        Assert.False(hasNonFinite);
        Assert.True(maxAbsErr <= 1e-4, $"Expected maxAbsErr <= 1e-4, got {maxAbsErr}");
        Assert.True(cosSim >= 0.9999, $"Expected cosSim >= 0.9999, got {cosSim}");
        Assert.True(coopUs > 0.0 && eagerUs > 0.0);
    }
}
