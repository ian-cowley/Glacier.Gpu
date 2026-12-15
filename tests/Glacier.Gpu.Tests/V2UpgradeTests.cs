// <copyright file="V2UpgradeTests.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using Glacier.Gpu.Common;
using Glacier.Gpu.Compilation;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;
using Glacier.Gpu.Factory;
using Vortice.Direct3D12;
using Xunit;
using Xunit.Abstractions;

namespace Glacier.Gpu.Tests;

public unsafe class V2UpgradeTests(ITestOutputHelper output)
{
    private const int TestElementCount = 1024;

    [Fact]
    public void GpuBuffer_HostMapped_FullAndSlicedTransfers_WorkWithoutGpu()
    {
        using var hostA = PinnedHostBuffer<float>.AllocateHost(64);
        using var hostB = PinnedHostBuffer<float>.AllocateHost(64);

        using var bufA = new GpuBuffer<float>(
            hostA.HostPointer,
            (ulong)hostA.HostPointer,
            64,
            GpuDeviceType.Unknown,
            GpuBackendKind.HostMapped);
        using var bufB = new GpuBuffer<float>(
            hostB.HostPointer,
            (ulong)hostB.HostPointer,
            64,
            GpuDeviceType.Unknown,
            GpuBackendKind.HostMapped);

        Assert.Equal(GpuBackendKind.HostMapped, bufA.BackendKind);

        float[] full = new float[64];
        for (int i = 0; i < full.Length; i++) full[i] = i + 1.5f;
        bufA.CopyFromHost(full);

        // Slice upload at offset 16
        float[] patch = [999.0f, 888.0f, 777.0f, 666.0f];
        bufA.CopyFromHost(patch, dstElementOffset: 16);

        // Slice device copy from bufA[16..20] -> bufB[8..12]
        bufB.CopyFromDevice(bufA, srcElementOffset: 16, dstElementOffset: 8, elementCount: 4);

        float[] readSlice = new float[4];
        bufB.CopyToHost(readSlice, srcElementOffset: 8);
        Assert.Equal(patch, readSlice);

        Assert.Throws<ArgumentOutOfRangeException>(() => bufA.CopyFromHost(patch, dstElementOffset: 62));
        Assert.Throws<ArgumentOutOfRangeException>(() => bufA.CopyToHost(readSlice, srcElementOffset: 62));
        Assert.Throws<ArgumentOutOfRangeException>(() => bufB.CopyFromDevice(bufA, srcElementOffset: 62, dstElementOffset: 0, elementCount: 4));
    }

    [Fact]
    public void GpuBuffer_CrossBackendCopyFromDevice_ThrowsNotSupportedException()
    {
        using var hostA = PinnedHostBuffer<float>.AllocateHost(16);
        using var hostB = PinnedHostBuffer<float>.AllocateHost(16);

        using var bufCudaTag = new GpuBuffer<float>(hostA.HostPointer, 0, 16, GpuDeviceType.NvidiaDiscrete, GpuBackendKind.Cuda);
        using var bufHipTag = new GpuBuffer<float>(hostB.HostPointer, 0, 16, GpuDeviceType.AmdIntegratedApu, GpuBackendKind.Hip);

        Assert.Throws<NotSupportedException>(() => bufHipTag.CopyFromDevice(bufCudaTag));
    }

    [Fact]
    public void DeviceSync_ValidationAndGuards_AreSafe()
    {
        Assert.Throws<ArgumentNullException>(() => DeviceSync.Synchronize(null!));
        Assert.Throws<ArgumentNullException>(() => DeviceSync.SynchronizeVulkan((VulkanContext)null!));
        Assert.Throws<ArgumentNullException>(() => DeviceSync.SynchronizeVulkan((VulkanEngine)null!));
        Assert.Throws<ArgumentNullException>(() => DeviceSync.SynchronizeD3D12(null!));
        Assert.Throws<ArgumentNullException>(() => DeviceSync.SynchronizeMetal(null!));
        Assert.Throws<ArgumentNullException>(() => DeviceSync.WaitForBuffer<float>(null!));

        using var uninitAmd = new AmdRdnaEngine();
        Assert.Throws<InvalidOperationException>(() => DeviceSync.Synchronize(uninitAmd));
        Assert.False(DeviceSync.TrySynchronize(uninitAmd, out Exception? err));
        Assert.Null(err);
        Assert.False(DeviceSync.TrySynchronize(null, out _));

        DeviceSync.SynchronizeAll(null, uninitAmd, null);

        var disposedBuf = new GpuBuffer<float>(IntPtr.Zero, 0, 4, GpuDeviceType.Unknown, GpuBackendKind.HostMapped);
        disposedBuf.Dispose();
        Assert.Throws<ObjectDisposedException>(() => DeviceSync.WaitForBuffer(disposedBuf));
    }

    [Fact]
    public void HsacoBundle_EmbeddedMultiArchBundle_ParsesAllCov5TargetsAndExtractsElf()
    {
        HsacoBundleInfo? info = AmdRdnaEngine.InspectEmbeddedHsaco();
        Assert.NotNull(info);
        Assert.True(info.IsBundled);
        Assert.True(info.HasCodeObjectV5);
        Assert.False(info.ContainsCodeObjectV6);

        string[] expectedTargets = ["gfx1100", "gfx1150", "gfx1200", "gfx1201", "gfx90a", "gfx942", "gfx950"];
        byte[] rawBundle = ReadEmbeddedHsacoBytes();

        foreach (string target in expectedTargets)
        {
            Assert.True(HsacoBundle.ContainsTarget(rawBundle, target), $"Missing target '{target}' in embedded HSACO bundle.");
            HsacoValidationResult validation = HsacoBundle.ValidateCov5(rawBundle, target);
            Assert.True(validation.IsValid, $"Validation failed for '{target}': {validation.DiagnosticMessage}");
            Assert.True(validation.IsWindowsCompatible);
            Assert.True(validation.SupportsTargetArch);
            Assert.Equal(HsacoCodeObjectVersion.CodeObjectV5, validation.CodeObjectVersion);

            byte[] extractedElf = HsacoBundle.ExtractTargetElf(rawBundle, target);
            HsacoBundleInfo elfInfo = HsacoBundle.Inspect(extractedElf);
            Assert.False(elfInfo.IsBundled);
            Assert.Single(elfInfo.Entries);
            Assert.Equal(HsacoCodeObjectVersion.CodeObjectV5, elfInfo.Entries[0].CodeObjectVersion);
            int expectedWarp = target.StartsWith("gfx9", StringComparison.Ordinal) ? 64 : 32;
            Assert.Equal(expectedWarp, elfInfo.Entries[0].WarpSize);
        }
    }

    [Fact]
    public void HsacoBundle_CreateBundle_And_Cov6Rejection_WorkDeterministically()
    {
        byte[] rawBundle = ReadEmbeddedHsacoBytes();
        byte[] gfx1150Elf = HsacoBundle.ExtractTargetElf(rawBundle, "gfx1150");
        byte[] gfx942Elf = HsacoBundle.ExtractTargetElf(rawBundle, "gfx942");

        byte[] rebuilt = HsacoBundle.CreateBundle(
        [
            ("gfx1150", gfx1150Elf),
            ("gfx942", gfx942Elf)
        ]);

        HsacoBundleInfo rebuiltInfo = HsacoBundle.Inspect(rebuilt);
        Assert.True(rebuiltInfo.IsBundled);
        Assert.True(rebuiltInfo.HasCodeObjectV5);
        Assert.False(rebuiltInfo.ContainsCodeObjectV6);
        Assert.True(HsacoBundle.ContainsTarget(rebuilt, "gfx1150"));
        Assert.True(HsacoBundle.ContainsTarget(rebuilt, "gfx942"));
        Assert.Equal(gfx1150Elf, HsacoBundle.ExtractTargetElf(rebuilt, "gfx1150"));

        // Mutate EI_ABIVERSION (byte 8) to 4 (Code Object V6) and verify early diagnostic rejection.
        byte[] cov6Elf = (byte[])gfx1150Elf.Clone();
        cov6Elf[8] = 4;
        HsacoValidationResult cov6Check = HsacoBundle.ValidateCov5(cov6Elf, "gfx1150");
        Assert.False(cov6Check.IsValid);
        Assert.False(cov6Check.IsWindowsCompatible);
        Assert.Equal(HsacoCodeObjectVersion.CodeObjectV6, cov6Check.CodeObjectVersion);
        Assert.Contains("303", cov6Check.DiagnosticMessage, StringComparison.Ordinal);
    }

    [Fact]
    public void PinnedHostBuffer_CpuFallback_CopyAndDispose_WorkSafely()
    {
        using var host = PinnedHostBuffer<double>.AllocateHost(32);
        Assert.Equal(32, host.ElementCount);
        Assert.Equal(32, host.Length);
        Assert.Equal((nuint)(32 * sizeof(double)), host.SizeInBytes);
        Assert.False(host.IsDriverPinned);
        Assert.False(host.IsDeviceMapped);
        Assert.Equal(GpuBackendKind.HostMapped, host.BackendKind);

        double[] patch = [1.25, 2.5, 3.75, 5.0];
        host.CopyFrom(patch, dstElementOffset: 10);

        double[] readBack = new double[4];
        host.CopyTo(readBack, srcElementOffset: 10);
        Assert.Equal(patch, readBack);

        Assert.Throws<ArgumentOutOfRangeException>(() => host.CopyFrom(patch, dstElementOffset: 30));
        Assert.Throws<ArgumentOutOfRangeException>(() => host.CopyTo(readBack, srcElementOffset: 30));

        host.Dispose();
        Assert.True(host.IsDisposed);
        Assert.Throws<ObjectDisposedException>(() => host.Span[0]);
    }

    [Fact]
    public void MetalAndPolymorphicHelpers_WithMockRuntime_ExecuteInCiWithoutAppleHardware()
    {
        using var mockRuntime = new MinimalMockMetalRuntime();
        using var metalEngine = new MetalComputeEngine(mockRuntime, deviceIndex: 0);
        metalEngine.Initialize();

        GpuMemoryCapabilities caps = GpuMemoryCapabilities.FromEngine(metalEngine);
        Assert.Equal(GpuBackendKind.Metal, caps.BackendKind);
        Assert.True(caps.IsUnifiedMemory);
        Assert.False(caps.PreferDeviceLocalStaging);

        using var bufA = GpuBuffer<float>.Allocate(metalEngine, 64);
        using var bufB = GpuBuffer<float>.AllocateMetal(metalEngine, 64);
        Assert.Equal(GpuBackendKind.Metal, bufA.BackendKind);
        Assert.Equal(GpuDeviceType.AppleSiliconMetal, bufA.DeviceType);

        float[] data = new float[64];
        for (int i = 0; i < data.Length; i++) data[i] = i * 0.5f;
        bufA.CopyFromHost(data);
        bufB.CopyFromDevice(bufA, srcElementOffset: 8, dstElementOffset: 16, elementCount: 12);

        float[] slice = new float[12];
        bufB.CopyToHost(slice, srcElementOffset: 16);
        Assert.Equal(data[8..20], slice);

        DeviceSync.WaitForBuffer(bufB);
        DeviceSync.SynchronizeMetal(metalEngine);

        using var pool = new GpuBufferPool<float>(metalEngine);
        var rented1 = pool.Rent(100);
        Assert.Equal(128, rented1.ElementCount);
        Assert.Equal(1, pool.ActiveRentedCount);
        pool.Return(rented1);
        Assert.Equal(1, pool.PooledCount);
        Assert.Equal(0, pool.ActiveRentedCount);

        var rented2 = pool.Rent(100);
        Assert.Same(rented1, rented2);
        pool.Return(rented2);
        pool.Trim();
        Assert.Equal(0, pool.PooledCount);
    }

    [Fact]
    public void VulkanContext_And_HipRtc_CiGuards_NeverThrowWhenDriversAbsent()
    {
        bool vkSupported = VulkanContext.IsSupported;
        var vkDevices = VulkanContext.EnumerateDevices();
        Assert.NotNull(vkDevices);
        if (!vkSupported)
        {
            Assert.Empty(vkDevices);
            Assert.Null(GpuEngineFactory.TryCreateVulkanEngine());
        }

        bool compiled = HipDriver.TryCompileCov5WithHipRtc("__global__ void noop() {}", "gfx1150", out byte[] hsaco, out _);
        if (!HipDriver.IsHipRtcAvailable())
        {
            Assert.False(compiled);
            Assert.Empty(hsaco);
        }
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void GpuBuffer_Cuda_FullAndOffsetSlices_And_Helpers_Roundtrip()
    {
        if (!CuDriver.IsAvailable()) return;

        using var engine = new NvidiaSassEngine();
        engine.Initialize();

        GpuMemoryCapabilities caps = GpuMemoryCapabilities.FromEngine(engine);
        Assert.Equal(GpuBackendKind.Cuda, caps.BackendKind);
        Assert.True(caps.SupportsAsyncCopy);
        Assert.True(caps.SupportsPersistentRingBuffer);

        using var bufA = GpuBuffer<float>.Allocate(engine, TestElementCount);
        using var bufB = GpuBuffer<float>.AllocateCuda(TestElementCount);
        Assert.Equal(GpuBackendKind.Cuda, bufA.BackendKind);

        using var pinned = PinnedHostBuffer<float>.AllocateOptimal(engine, TestElementCount);
        Assert.True(pinned.IsDriverPinned);
        Assert.True(pinned.IsDeviceMapped);
        for (int i = 0; i < TestElementCount; i++) pinned.Span[i] = i * 1.25f + 3.0f;

        bufA.CopyFromHost(pinned.ReadOnlySpan);
        float[] patch = [-11f, -22f, -33f, -44f];
        bufA.CopyFromHost(patch, dstElementOffset: 128);

        bufB.CopyFromDevice(bufA);
        bufB.CopyFromDevice(bufA, srcElementOffset: 128, dstElementOffset: 256, elementCount: 4);
        DeviceSync.WaitForBuffer(bufB);

        float[] downloaded = new float[TestElementCount];
        bufB.CopyToHost(downloaded);
        Assert.Equal(pinned.ReadOnlySpan[0], downloaded[0]);
        Assert.Equal(patch, downloaded[256..260]);

        float[] sliceOut = new float[4];
        bufB.CopyToHost(sliceOut, srcElementOffset: 256);
        Assert.Equal(patch, sliceOut);

        using var pool = new GpuBufferPool<float>(engine);
        var pooled = pool.Rent(500);
        Assert.Equal(512, pooled.ElementCount);
        pool.Return(pooled);
        Assert.Equal(1, pool.PooledCount);

        output.WriteLine($"[CUDA] {engine.DeviceInfo.DeviceName} ({engine.DeviceInfo.Architecture}) verified {TestElementCount}-elem full+slice transfers & pool.");
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void GpuBuffer_Hip_FullAndOffsetSlices_And_HsacoLoad_Roundtrip()
    {
        if (!HipDriver.IsAvailable()) return;

        using var engine = new AmdRdnaEngine();
        engine.Initialize();

        GpuMemoryCapabilities caps = GpuMemoryCapabilities.FromEngine(engine);
        Assert.Equal(GpuBackendKind.Hip, caps.BackendKind);
        Assert.True(caps.WarpSize == 32 || caps.WarpSize == 64);

        // Verify LoadModuleForCurrentArch extracts and loads the embedded COv5 target slice
        byte[] embedded = ReadEmbeddedHsacoBytes();
        IntPtr mod = engine.LoadModuleForCurrentArch(embedded);
        Assert.NotEqual(IntPtr.Zero, mod);
        IntPtr fn = engine.GetFunction(mod, "vector_add");
        Assert.NotEqual(IntPtr.Zero, fn);
        engine.UnloadModule(mod);

        using var bufA = GpuBuffer<float>.Allocate(engine, TestElementCount);
        using var bufB = GpuBuffer<float>.AllocateHip(engine, TestElementCount);
        Assert.Equal(GpuBackendKind.Hip, bufA.BackendKind);

        using var pinned = PinnedHostBuffer<float>.AllocateOptimal(engine, TestElementCount);
        Assert.True(pinned.IsDriverPinned);
        for (int i = 0; i < TestElementCount; i++) pinned.Span[i] = (i + 1) * 0.75f;

        bufA.CopyFromHost(pinned.ReadOnlySpan);
        float[] patch = [101.5f, 202.5f, 303.5f, 404.5f];
        bufA.CopyFromHost(patch, dstElementOffset: 64);

        bufB.CopyFromDevice(bufA);
        bufB.CopyFromDevice(bufA, srcElementOffset: 64, dstElementOffset: 300, elementCount: 4);
        DeviceSync.WaitForBuffer(bufB);
        DeviceSync.SynchronizeHip(deviceOrdinal: engine.DeviceOrdinal);

        float[] downloaded = new float[TestElementCount];
        bufB.CopyToHost(downloaded);
        Assert.Equal(pinned.ReadOnlySpan[0], downloaded[0]);
        Assert.Equal(patch, downloaded[300..304]);

        float[] sliceOut = new float[4];
        bufB.CopyToHost(sliceOut, srcElementOffset: 300);
        Assert.Equal(patch, sliceOut);

        output.WriteLine($"[HIP] {engine.DeviceInfo.DeviceName} ({engine.DeviceInfo.Architecture}, gcnArch={engine.GcnArchName}, Wave{caps.WarpSize}) verified full+slice transfers & COv5 module load.");
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void GpuBuffer_Vulkan_AllAdapters_FullSlices_And_MegaArenaSlice_Roundtrip()
    {
        if (!VulkanDriver.IsAvailable() || !VulkanContext.IsSupported) return;

        var devices = VulkanContext.EnumerateDevices();
        if (devices.Count == 0) return;

        int testedAdapters = 0;
        foreach (var dev in devices)
        {
            if (dev.DeviceType == VulkanDriver.VK_PHYSICAL_DEVICE_TYPE_CPU) continue;

            using var engine = new VulkanEngine(dev.Ordinal);
            engine.Initialize();
            testedAdapters++;

            GpuMemoryCapabilities caps = GpuMemoryCapabilities.FromEngine(engine);
            Assert.Equal(GpuBackendKind.Vulkan, caps.BackendKind);

            using var bufA = GpuBuffer<float>.Allocate(engine, TestElementCount);
            using var bufB = GpuBuffer<float>.AllocateVulkan(engine, TestElementCount);
            Assert.Equal(GpuBackendKind.Vulkan, bufA.BackendKind);

            float[] initial = new float[TestElementCount];
            for (int i = 0; i < initial.Length; i++) initial[i] = i * 2.0f + 1.0f;

            bufA.CopyFromHost(initial);
            float[] patch = [55.25f, 66.25f, 77.25f, 88.25f];
            bufA.CopyFromHost(patch, dstElementOffset: 200);

            bufB.CopyFromDevice(bufA);
            bufB.CopyFromDevice(bufA, srcElementOffset: 200, dstElementOffset: 400, elementCount: 4);
            DeviceSync.WaitForBuffer(bufB);

            float[] downloaded = new float[TestElementCount];
            bufB.CopyToHost(downloaded);
            Assert.Equal(initial[0], downloaded[0]);
            Assert.Equal(patch, downloaded[400..404]);

            // Verify VulkanMegaArena non-zero slice Offset handling (both UMA host-mapped and discrete staging paths)
            using var arena = engine.CreateMegaArena(defaultSlabBytes: 8UL * 1024UL * 1024UL, preferHostMapped: !engine.PreferDeviceLocalStaging);
            VulkanBufferSlice slice0 = arena.Allocate<float>(256);
            VulkanBufferSlice slice1 = arena.Allocate<float>(256, alignment: 4096);
            Assert.True(slice1.Offset >= 4096);

            using var sliceBuf0 = GpuBuffer<float>.FromVulkanSlice(engine.Context, slice0, 256);
            using var sliceBuf1 = GpuBuffer<float>.FromVulkanSlice(engine.Context, slice1, 256);

            float[] s0Data = new float[256];
            for (int i = 0; i < s0Data.Length; i++) s0Data[i] = 1000.0f + i;
            sliceBuf0.CopyFromHost(s0Data);
            sliceBuf1.CopyFromDevice(sliceBuf0, srcElementOffset: 32, dstElementOffset: 64, elementCount: 16);

            float[] s1Check = new float[16];
            sliceBuf1.CopyToHost(s1Check, srcElementOffset: 64);
            Assert.Equal(s0Data[32..48], s1Check);

            output.WriteLine($"[Vulkan:{dev.Ordinal}] {engine.DeviceInfo.DeviceName} (PreferStaging={engine.PreferDeviceLocalStaging}) verified full+slice+MegaArena(offset={slice1.Offset}) transfers.");
        }

        Assert.True(testedAdapters > 0);
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void GpuBuffer_D3D12_BothDeviceAndEngineOverloads_FullAndOffsetSlices_Roundtrip()
    {
        if (!OperatingSystem.IsWindows() || !GpuEngineFactory.HasD3D12) return;
        RunD3D12RoundtripWindows();
    }

    [SupportedOSPlatform("windows")]
    private void RunD3D12RoundtripWindows()
    {
        using var engine = new D3D12ComputeEngine();
        try
        {
            engine.Initialize();
        }
        catch (PlatformNotSupportedException)
        {
            return;
        }

        GpuMemoryCapabilities caps = GpuMemoryCapabilities.FromEngine(engine);
        Assert.Equal(GpuBackendKind.D3D12, caps.BackendKind);

        // 1. Existing v1.5.0 signature: AllocateD3D12(ID3D12Device, ...) must preserve DirectMlGeneric while enabling transfers
        using var rawDevBufA = GpuBuffer<float>.AllocateD3D12(engine.Device, TestElementCount, ResourceFlags.AllowUnorderedAccess);
        using var rawDevBufB = GpuBuffer<float>.AllocateD3D12(engine.Device, TestElementCount, ResourceFlags.AllowUnorderedAccess);
        Assert.Equal(GpuDeviceType.DirectMlGeneric, rawDevBufA.DeviceType);
        Assert.Equal(GpuBackendKind.D3D12, rawDevBufA.BackendKind);

        // 2. Engine-bound signature: AllocateD3D12(D3D12ComputeEngine, ...) and polymorphic Allocate(engine, ...)
        using var engBuf = GpuBuffer<float>.Allocate(engine, TestElementCount);
        Assert.Equal(GpuBackendKind.D3D12, engBuf.BackendKind);
        Assert.Equal(engine.DeviceInfo.DeviceType, engBuf.DeviceType);

        float[] hostData = new float[TestElementCount];
        for (int i = 0; i < hostData.Length; i++) hostData[i] = i * 0.5f - 10.0f;

        rawDevBufA.CopyFromHost(hostData);
        float[] patch = [1234.5f, 2345.5f, 3456.5f, 4567.5f];
        rawDevBufA.CopyFromHost(patch, dstElementOffset: 64);

        rawDevBufB.CopyFromDevice(rawDevBufA);
        engBuf.CopyFromDevice(rawDevBufA, srcElementOffset: 64, dstElementOffset: 128, elementCount: 4);

        // Same-resource slice copy (tests D3D12TransferContext scratch path)
        engBuf.CopyFromDevice(engBuf, srcElementOffset: 128, dstElementOffset: 256, elementCount: 4);
        DeviceSync.WaitForBuffer(engBuf);

        float[] checkRaw = new float[TestElementCount];
        rawDevBufB.CopyToHost(checkRaw);
        Assert.Equal(hostData[0], checkRaw[0]);
        Assert.Equal(patch, checkRaw[64..68]);

        float[] checkSelf = new float[4];
        engBuf.CopyToHost(checkSelf, srcElementOffset: 256);
        Assert.Equal(patch, checkSelf);

        output.WriteLine($"[D3D12] {engine.DeviceInfo.DeviceName} ({engine.DeviceInfo.Architecture}) verified ID3D12Device + Engine GpuBuffer transfers.");
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void DeviceSync_HeterogeneousMultiGpu_SynchronizesAllAvailableBackends()
    {
        using var nv = GpuEngineFactory.TryCreateNvidiaEngine();
        using var amd = HipDriver.IsAvailable() ? CreateHipEngineOrNull() : null;
        using var vk = GpuEngineFactory.TryCreateVulkanEngine();
        using var d3d = GpuEngineFactory.TryCreateD3D12Engine();

        DeviceSync.SynchronizeAll(nv, amd, vk, d3d);

        if (nv is not null && amd is not null)
        {
            using var cuBuf = GpuBuffer<float>.Allocate(nv, 64);
            using var hipBuf = GpuBuffer<float>.Allocate(amd, 64);
            Assert.Throws<NotSupportedException>(() => hipBuf.CopyFromDevice(cuBuf));

            float[] seed = new float[64];
            for (int i = 0; i < seed.Length; i++) seed[i] = i + 0.25f;
            cuBuf.CopyFromHost(seed);

            using var staging = PinnedHostBuffer<float>.AllocateCuda(64, deviceMapped: false);
            cuBuf.CopyToHost(staging.Span);
            hipBuf.CopyFromHost(staging.ReadOnlySpan);

            float[] verify = new float[64];
            hipBuf.CopyToHost(verify);
            Assert.Equal(seed, verify);
        }
    }

    private static AmdRdnaEngine? CreateHipEngineOrNull()
    {
        try
        {
            var eng = new AmdRdnaEngine();
            eng.Initialize();
            return eng;
        }
        catch
        {
            return null;
        }
    }

    private static byte[] ReadEmbeddedHsacoBytes()
    {
        var asm = typeof(AmdRdnaEngine).Assembly;
        foreach (string name in asm.GetManifestResourceNames())
        {
            if (name.EndsWith("glacier_gpu_kernels.hsaco", StringComparison.OrdinalIgnoreCase))
            {
                using Stream s = asm.GetManifestResourceStream(name)!;
                byte[] buf = new byte[s.Length];
                s.ReadExactly(buf);
                return buf;
            }
        }

        string diskPath = Path.Combine(AppContext.BaseDirectory, "Kernels", "glacier_gpu_kernels.hsaco");
        return File.ReadAllBytes(diskPath);
    }

    private sealed class MinimalMockMetalRuntime : IMetalRuntime, IDisposable
    {
        private readonly Dictionary<IntPtr, (IntPtr Ptr, nuint Len)> _buffers = [];
        private long _nextHandle = 0x2000;

        public bool IsAvailable => true;
        public int GetDeviceCount() => 1;
        public IntPtr CreateDevice(int deviceIndex = 0) => (IntPtr)_nextHandle++;
        public void RetainObject(IntPtr handle) { }
        public void ReleaseObject(IntPtr handle)
        {
            if (_buffers.Remove(handle, out var info))
                NativeMemory.Free((void*)info.Ptr);
        }

        public MetalDeviceProperties GetDeviceProperties(IntPtr device)
            => new("Apple M4 Max", HasUnifiedMemory: true, IsLowPower: false, IsHeadless: false,
                RecommendedMaxWorkingSetSize: 32UL << 30, MaxThreadsPerThreadgroupWidth: 1024,
                HighestSupportedFamily: MTLGPUFamily.Apple9);

        public bool SupportsFamily(IntPtr device, MTLGPUFamily family) => family <= MTLGPUFamily.Apple9;
        public IntPtr CreateCommandQueue(IntPtr device) => (IntPtr)_nextHandle++;

        public IntPtr CreateSharedBuffer(IntPtr device, nuint byteLength)
        {
            IntPtr handle = (IntPtr)_nextHandle++;
            void* ptr = NativeMemory.AllocZeroed(Math.Max((nuint)16, byteLength));
            _buffers[handle] = ((IntPtr)ptr, byteLength);
            return handle;
        }

        public IntPtr CreateSharedBufferWithBytes(IntPtr device, ReadOnlySpan<byte> data)
        {
            IntPtr h = CreateSharedBuffer(device, (nuint)data.Length);
            if (!data.IsEmpty)
                data.CopyTo(new Span<byte>((void*)_buffers[h].Ptr, data.Length));
            return h;
        }

        public IntPtr GetBufferContents(IntPtr buffer) => _buffers.TryGetValue(buffer, out var info) ? info.Ptr : IntPtr.Zero;
        public nuint GetBufferLength(IntPtr buffer) => _buffers.TryGetValue(buffer, out var info) ? info.Len : 0;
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
            foreach (var b in _buffers.Values) NativeMemory.Free((void*)b.Ptr);
            _buffers.Clear();
        }
    }
}
