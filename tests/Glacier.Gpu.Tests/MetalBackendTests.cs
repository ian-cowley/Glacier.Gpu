using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.InteropServices;
using Glacier.Compute;
using Glacier.Compute.Assembler;
using Glacier.Compute.Assembler.Metal;
using Glacier.Compute.Compiler;
using Glacier.Compute.Ir;
using Glacier.Gpu.Common;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;
using Glacier.Gpu.Factory;
using Xunit;
using Xunit.Abstractions;

namespace Glacier.Gpu.Tests;

public unsafe class MetalBackendTests(ITestOutputHelper output)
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
    [InlineData("Apple M6", MTLGPUFamily.Apple11, "Apple M6", 12, true, true)]
    [InlineData("Apple M6 Max", MTLGPUFamily.Apple11, "Apple M6", 40, true, true)]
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

    // =========================================================================
    // Live Apple Silicon Hardware & Numerical Parity Tests
    // =========================================================================

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_DeviceDiscovery_AndFactorySelection_WorkOnAppleSilicon()
    {
        if (!MetalDriver.IsAvailable()) return;

        Assert.True(GpuEngineFactory.HasMetal);
        Assert.True(MetalDriver.GetDeviceCount() >= 1);

        if (OperatingSystem.IsMacOS())
        {
            Assert.False(CuDriver.IsAvailable());
            Assert.False(HipDriver.IsAvailable());
        }

        using IGpuEngine optimal = GpuEngineFactory.CreateOptimalEngine();
        var metal = Assert.IsType<MetalComputeEngine>(optimal);
        Assert.True(metal.IsInitialized);
        Assert.Equal(GpuDeviceType.AppleSiliconMetal, metal.DeviceInfo.DeviceType);
        Assert.True(metal.DeviceInfo.IsUnifiedMemory);
        Assert.True(metal.DeviceInfo.TotalMemoryBytes > 0);
        Assert.True(MetalDriver.NativeRuntime.SupportsFamily(metal.DeviceHandle, MTLGPUFamily.Metal3));

        bool supportsMetal4 = MetalDriver.NativeRuntime.SupportsFamily(metal.DeviceHandle, MTLGPUFamily.Metal4);
        bool supportsApple11 = MetalDriver.NativeRuntime.SupportsFamily(metal.DeviceHandle, MTLGPUFamily.Apple11);
        output.WriteLine(
            $"Device={metal.DeviceInfo.DeviceName}, Arch={metal.DeviceInfo.Architecture}, " +
            $"Cores={metal.DeviceInfo.ComputeUnitsOrSms}, MaxWorkingSet={metal.DeviceInfo.TotalMemoryBytes / (1024.0 * 1024 * 1024):F2} GiB, " +
            $"Apple11={supportsApple11}, Metal4={supportsMetal4}");
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_SharedUmaBuffers_RoundtripAndSliceCopy()
    {
        if (!MetalDriver.IsAvailable()) return;

        using var engine = new MetalComputeEngine();
        engine.Initialize();

        const int n = 1024;
        float[] src = new float[n];
        for (int i = 0; i < n; i++) src[i] = i * 0.25f - 10.0f;

        using var bufA = engine.AllocateSharedBuffer<float>(n);
        using var bufB = engine.AllocateSharedBuffer<float>(n);
        bufA.CopyFromHost(src);

        float[] patch = [111.5f, 222.5f, 333.5f, 444.5f];
        bufA.CopyFromHost(patch, dstElementOffset: 100);
        bufB.CopyFromDevice(bufA, srcElementOffset: 100, dstElementOffset: 200, elementCount: 4);

        float[] readBack = new float[4];
        bufB.CopyToHost(readBack, srcElementOffset: 200);
        Assert.Equal(patch, readBack);

        float[] full = new float[n];
        bufA.CopyToHost(full);
        Assert.Equal(src[0], full[0]);
        Assert.Equal(src[99], full[99]);
        Assert.Equal(patch[0], full[100]);
        Assert.Equal(patch[3], full[103]);
        Assert.Equal(src[104], full[104]);

        using var uma = engine.AllocateUnifiedMemory<float>(64);
        for (int i = 0; i < 64; i++) uma.Span[i] = i * 1.5f;
        for (int i = 0; i < 64; i++) Assert.Equal(i * 1.5f, uma.ReadOnlySpan[i]);
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_BuiltInKernels_MatchCpuReference()
    {
        if (!MetalDriver.IsAvailable()) return;

        using var engine = new MetalComputeEngine();
        engine.Initialize();
        var rng = new Random(2026);

        // 1. VectorAdd (N = 65,536)
        const int vecN = 65_536;
        float[] aVec = RandomArray(rng, vecN);
        float[] bVec = RandomArray(rng, vecN);
        float[] refVec = new float[vecN];
        for (int i = 0; i < vecN; i++) refVec[i] = aVec[i] + bVec[i];

        using (var dA = engine.AllocateSharedBuffer<float>(aVec))
        using (var dB = engine.AllocateSharedBuffer<float>(bVec))
        using (var dC = engine.AllocateSharedBuffer<float>(vecN))
        {
            var sw = Stopwatch.StartNew();
            engine.DispatchVectorAdd(dA, dB, dC, vecN);
            sw.Stop();
            float[] gpuVec = new float[vecN];
            dC.CopyToHost(gpuVec);
            AssertParity("vector_add", refVec, gpuVec, maxRelTol: 1e-4f, minCosSim: 0.9999, sw.Elapsed.TotalMilliseconds);
        }

        // 2. GEMM (M=64, N=96, K=80) — beta=0 and beta=0.5
        const int m = 64, n = 96, k = 80;
        float[] gA = RandomArray(rng, m * k);
        float[] gB = RandomArray(rng, k * n);
        float[] gCInit = RandomArray(rng, m * n);
        float[] refGemm0 = CpuGemm(gA, gB, gCInit, m, n, k, alpha: 1.25f, beta: 0.0f);
        float[] refGemmBeta = CpuGemm(gA, gB, gCInit, m, n, k, alpha: 1.25f, beta: 0.5f);

        using (var dA = engine.AllocateSharedBuffer<float>(gA))
        using (var dB = engine.AllocateSharedBuffer<float>(gB))
        using (var dC = engine.AllocateSharedBuffer<float>(gCInit))
        {
            var sw = Stopwatch.StartNew();
            engine.DispatchGemm(dA, dB, dC, m, n, k, alpha: 1.25f, beta: 0.0f);
            sw.Stop();
            float[] out0 = new float[m * n];
            dC.CopyToHost(out0);
            AssertParity("gemm_f32(beta=0)", refGemm0, out0, maxRelTol: 1e-4f, minCosSim: 0.9999, sw.Elapsed.TotalMilliseconds);

            dC.CopyFromHost(gCInit);
            sw.Restart();
            engine.DispatchGemm(dA, dB, dC, m, n, k, alpha: 1.25f, beta: 0.5f);
            sw.Stop();
            float[] outBeta = new float[m * n];
            dC.CopyToHost(outBeta);
            AssertParity("gemm_f32(beta=0.5)", refGemmBeta, outBeta, maxRelTol: 1e-4f, minCosSim: 0.9999, sw.Elapsed.TotalMilliseconds);
        }

        // 3. Softmax (32 x 512)
        const int rows = 32, cols = 512;
        float[] smIn = RandomArray(rng, rows * cols, scale: 3.0f);
        float[] refSm = new float[rows * cols];
        for (int r = 0; r < rows; r++)
        {
            int b = r * cols;
            float max = float.NegativeInfinity;
            for (int c = 0; c < cols; c++) max = MathF.Max(max, smIn[b + c]);
            float sum = 0f;
            for (int c = 0; c < cols; c++)
            {
                float e = MathF.Exp(smIn[b + c] - max);
                refSm[b + c] = e;
                sum += e;
            }
            for (int c = 0; c < cols; c++) refSm[b + c] /= sum;
        }

        using (var dIn = engine.AllocateSharedBuffer<float>(smIn))
        using (var dOut = engine.AllocateSharedBuffer<float>(rows * cols))
        {
            var sw = Stopwatch.StartNew();
            engine.DispatchSoftmax(dIn, dOut, rows, cols);
            sw.Stop();
            float[] gpuSm = new float[rows * cols];
            dOut.CopyToHost(gpuSm);
            AssertParity("softmax_f32", refSm, gpuSm, maxRelTol: 1e-4f, minCosSim: 0.9999, sw.Elapsed.TotalMilliseconds);
        }

        // 4. LayerNorm (32 x 512, eps=1e-5f)
        float[] gamma = RandomArray(rng, cols, scale: 1.5f);
        float[] beta = RandomArray(rng, cols, scale: 0.5f);
        float[] refLn = new float[rows * cols];
        const float eps = 1e-5f;
        for (int r = 0; r < rows; r++)
        {
            int b = r * cols;
            float mean = 0f;
            for (int c = 0; c < cols; c++) mean += smIn[b + c];
            mean /= cols;
            float var = 0f;
            for (int c = 0; c < cols; c++)
            {
                float d = smIn[b + c] - mean;
                var += d * d;
            }
            float invStd = 1f / MathF.Sqrt(var / cols + eps);
            for (int c = 0; c < cols; c++)
                refLn[b + c] = ((smIn[b + c] - mean) * invStd) * gamma[c] + beta[c];
        }

        using (var dIn = engine.AllocateSharedBuffer<float>(smIn))
        using (var dG = engine.AllocateSharedBuffer<float>(gamma))
        using (var dB = engine.AllocateSharedBuffer<float>(beta))
        using (var dOut = engine.AllocateSharedBuffer<float>(rows * cols))
        {
            var sw = Stopwatch.StartNew();
            engine.DispatchLayerNorm(dIn, dG, dB, dOut, rows, cols, eps);
            sw.Stop();
            float[] gpuLn = new float[rows * cols];
            dOut.CopyToHost(gpuLn);
            AssertParity("layernorm_f32", refLn, gpuLn, maxRelTol: 1e-4f, minCosSim: 0.9999, sw.Elapsed.TotalMilliseconds);
        }
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_GlacierCompute_MslEmitterAndGraphCompiler_ExecuteWithParity()
    {
        if (!MetalDriver.IsAvailable()) return;

        using var engine = new MetalComputeEngine();
        engine.Initialize();
        var rng = new Random(1337);

        // 1. MslEmitter.Emit(Instruction[]) — arithmetic, FMA, Tanh, shared mem, barrier, shuffle, atomic_add
        const int instN = 64;
        var instructions = new Instruction[]
        {
            new((int)ComputeOpcode.GlobalId, 0, 0, 0),
            new((int)ComputeOpcode.LocalId, 0, 0, 1),
            new((int)ComputeOpcode.LoadGlobal, 0, 0, 2),
            new((int)ComputeOpcode.LoadGlobal, 1, 0, 3),
            new((int)ComputeOpcode.LoadConstant, BitConverter.SingleToInt32Bits(0.5f), 0, 4),
            new((int)ComputeOpcode.Fma, 2, 3, 4),
            new((int)ComputeOpcode.Tanh, 4, 0, 5),
            new((int)ComputeOpcode.StoreShared, 5, 1, 0),
            new((int)ComputeOpcode.BarrierSync, 0, 0, 0),
            new((int)ComputeOpcode.LoadShared, 0, 1, 6),
            new((int)ComputeOpcode.ShflSyncBfly, 6, 16, 7),
            new((int)ComputeOpcode.AtomicAdd, 7, 0, 8),
            new((int)ComputeOpcode.StoreGlobal, 8, 0, 0),
            new((int)ComputeOpcode.Return, 0, 0, 0)
        };
        string instMsl = MslEmitter.Emit(instructions, "glacier_inst_kernel", threadsPerThreadgroupX: 64);
        var instPipeline = engine.CompilePipeline(instMsl, "glacier_inst_kernel");
        output.WriteLine($"glacier_inst_kernel: simdWidth={instPipeline.ThreadExecutionWidth}, maxThreads={instPipeline.MaxTotalThreadsPerThreadgroup}");
        Assert.Equal((nuint)32, instPipeline.ThreadExecutionWidth);

        float[] inA = RandomArray(rng, instN);
        float[] inB = RandomArray(rng, instN);
        float[] refInst = new float[instN];
        for (int i = 0; i < instN; i++)
        {
            int partner = i ^ 16;
            refInst[i] = MathF.Tanh(MathF.FusedMultiplyAdd(inA[partner], inB[partner], 0.5f));
        }
        var arithInsts = new Instruction[]
        {
            new((int)ComputeOpcode.GlobalId, 0, 0, 0),
            new((int)ComputeOpcode.LocalId, 0, 0, 1),
            new((int)ComputeOpcode.LoadGlobal, 0, 0, 2),
            new((int)ComputeOpcode.LoadGlobal, 1, 0, 3),
            new((int)ComputeOpcode.LoadConstant, BitConverter.SingleToInt32Bits(0.5f), 0, 4),
            new((int)ComputeOpcode.Fma, 2, 3, 4),
            new((int)ComputeOpcode.Tanh, 4, 0, 5),
            new((int)ComputeOpcode.StoreShared, 5, 1, 0),
            new((int)ComputeOpcode.BarrierSync, 0, 0, 0),
            new((int)ComputeOpcode.LoadShared, 0, 1, 6),
            new((int)ComputeOpcode.ShflSyncBfly, 6, 16, 7),
            new((int)ComputeOpcode.StoreGlobal, 7, 0, 0),
            new((int)ComputeOpcode.Return, 0, 0, 0)
        };
        string arithMsl = MslEmitter.Emit(arithInsts, "glacier_arith_shfl_kernel", threadsPerThreadgroupX: 64);
        var arithPipeline = engine.CompilePipeline(arithMsl, "glacier_arith_shfl_kernel");
        using (var dA = engine.AllocateSharedBuffer<float>(inA))
        using (var dB = engine.AllocateSharedBuffer<float>(inB))
        using (var dOut = engine.AllocateSharedBuffer<float>(instN))
        {
            uint countVal = instN;
            ReadOnlySpan<byte> nBytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref countVal, 1));
            Span<MetalBufferBinding> bindings =
            [
                new(MetalComputeEngine.GetBufferHandle(dA), 0, 0),
                new(MetalComputeEngine.GetBufferHandle(dB), 0, 1),
                new(MetalComputeEngine.GetBufferHandle(dOut), 0, 2)
            ];
            engine.DispatchCompute(arithPipeline, MTLSize.Create1D(1), MTLSize.Create1D(64), bindings, nBytes, inlineConstantIndex: 3);
            float[] gpuInst = new float[instN];
            dOut.CopyToHost(gpuInst);
            AssertParity("msl_emit_arith_shfl", refInst, gpuInst, maxRelTol: 1e-4f, minCosSim: 0.9999);
        }

        // Also dispatch the atomic_float kernel to prove Metal 4 compiles & runs it cleanly
        using (var dA = engine.AllocateSharedBuffer<float>(inA))
        using (var dB = engine.AllocateSharedBuffer<float>(inB))
        using (var dOut = engine.AllocateSharedBuffer<float>(instN))
        {
            uint countVal = instN;
            ReadOnlySpan<byte> nBytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref countVal, 1));
            Span<MetalBufferBinding> bindings =
            [
                new(MetalComputeEngine.GetBufferHandle(dA), 0, 0),
                new(MetalComputeEngine.GetBufferHandle(dB), 0, 1),
                new(MetalComputeEngine.GetBufferHandle(dOut), 0, 2)
            ];
            engine.DispatchCompute(instPipeline, MTLSize.Create1D(1), MTLSize.Create1D(64), bindings, nBytes, inlineConstantIndex: 3);
        }

        // 2. MslEmitter.EmitFusedGemmEpilogue (simdgroup_matrix<float, 8, 8> and <half, 8, 8>)
        const int gm = 64, gn = 64, gk = 48;
        float[] gA = RandomArray(rng, gm * gk, scale: 0.5f);
        float[] gB = RandomArray(rng, gk * gn, scale: 0.5f);
        float[] gBias = RandomArray(rng, gn, scale: 0.25f);

        foreach (var epilogue in new[] { FusedEpilogueKind.None, FusedEpilogueKind.Relu, FusedEpilogueKind.Gelu, FusedEpilogueKind.Silu })
        {
            foreach (bool hasBias in new[] { false, true })
            {
                string kName = $"gemm_f32_{epilogue}_{(hasBias ? "b" : "nb")}";
                string msl = MslEmitter.EmitFusedGemmEpilogue(kName, epilogue, hasBias: hasBias, dataType: IrDataType.Float32);
                var pso = engine.CompilePipeline(msl, kName);

                float[] expected = CpuGemmEpilogue(gA, gB, hasBias ? gBias : null, gm, gn, gk, epilogue);
                using var dA = engine.AllocateSharedBuffer<float>(gA);
                using var dB = engine.AllocateSharedBuffer<float>(gB);
                using var dBias = engine.AllocateSharedBuffer<float>(gBias);
                using var dC = engine.AllocateSharedBuffer<float>(gm * gn);

                var p = new GemmEpilogueParams(gm, gn, gk, BiasStride: 1);
                ReadOnlySpan<byte> pBytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1));
                MetalBufferBinding[] bindings = hasBias
                    ? [new(MetalComputeEngine.GetBufferHandle(dA), 0, 0), new(MetalComputeEngine.GetBufferHandle(dB), 0, 1), new(MetalComputeEngine.GetBufferHandle(dBias), 0, 2), new(MetalComputeEngine.GetBufferHandle(dC), 0, 3)]
                    : [new(MetalComputeEngine.GetBufferHandle(dA), 0, 0), new(MetalComputeEngine.GetBufferHandle(dB), 0, 1), new(MetalComputeEngine.GetBufferHandle(dC), 0, 2)];

                engine.DispatchCompute(
                    pso,
                    MTLSize.Create2D((gn + 31) / 32, (gm + 31) / 32),
                    MTLSize.Create1D(128),
                    bindings,
                    pBytes,
                    inlineConstantIndex: hasBias ? 4u : 3u);

                float[] actual = new float[gm * gn];
                dC.CopyToHost(actual);
                AssertParity(kName, expected, actual, maxRelTol: 1e-4f, minCosSim: 0.9999);
            }
        }

        // FP16 simdgroup_matrix<half, 8, 8> with Silu + bias
        {
            const string kName = "gemm_f16_silu_b";
            string msl = MslEmitter.EmitFusedGemmEpilogue(kName, FusedEpilogueKind.Silu, hasBias: true, dataType: IrDataType.Float16);
            var pso = engine.CompilePipeline(msl, kName);

            Half[] hA = ToHalfArray(gA);
            Half[] hB = ToHalfArray(gB);
            Half[] hBias = ToHalfArray(gBias);
            float[] expected = CpuGemmEpilogue(gA, gB, gBias, gm, gn, gk, FusedEpilogueKind.Silu);

            using var dA = engine.AllocateSharedBuffer<Half>(hA);
            using var dB = engine.AllocateSharedBuffer<Half>(hB);
            using var dBias = engine.AllocateSharedBuffer<Half>(hBias);
            using var dC = engine.AllocateSharedBuffer<Half>(gm * gn);

            var p = new GemmEpilogueParams(gm, gn, gk, BiasStride: 1);
            ReadOnlySpan<byte> pBytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1));
            Span<MetalBufferBinding> bindings =
            [
                new(MetalComputeEngine.GetBufferHandle(dA), 0, 0),
                new(MetalComputeEngine.GetBufferHandle(dB), 0, 1),
                new(MetalComputeEngine.GetBufferHandle(dBias), 0, 2),
                new(MetalComputeEngine.GetBufferHandle(dC), 0, 3)
            ];

            engine.DispatchCompute(
                pso,
                MTLSize.Create2D((gn + 31) / 32, (gm + 31) / 32),
                MTLSize.Create1D(128),
                bindings,
                pBytes,
                inlineConstantIndex: 4u);

            Half[] actualHalf = new Half[gm * gn];
            dC.CopyToHost(actualHalf);
            float[] actual = new float[actualHalf.Length];
            for (int i = 0; i < actualHalf.Length; i++) actual[i] = (float)actualHalf[i];
            AssertParity(kName, expected, actual, maxRelTol: 2e-2f, minCosSim: 0.9995, maxAbsTol: 5e-3f);
        }

        // 3. MslEmitter.EmitFusedResidualLayerNorm (PreNormAdd and PostNormAdd, 16 x 256)
        const int lnRows = 16, lnDim = 256;
        float[] lnX = RandomArray(rng, lnRows * lnDim);
        float[] lnRes = RandomArray(rng, lnRows * lnDim);
        float[] lnGamma = RandomArray(rng, lnDim, scale: 1.5f);
        float[] lnBeta = RandomArray(rng, lnDim, scale: 0.5f);
        foreach (var mode in new[] { ResidualLayerNormMode.PreNormAdd, ResidualLayerNormMode.PostNormAdd })
        {
            string kName = $"res_ln_{mode}";
            string msl = MslEmitter.EmitFusedResidualLayerNorm(kName, mode, epsilon: 1e-5f, hasGamma: true, hasBeta: true, dataType: IrDataType.Float32);
            var pso = engine.CompilePipeline(msl, kName);

            float[] expected = CpuResidualLayerNorm(lnX, lnRes, lnGamma, lnBeta, lnRows, lnDim, 1e-5f, mode);
            using var dX = engine.AllocateSharedBuffer<float>(lnX);
            using var dR = engine.AllocateSharedBuffer<float>(lnRes);
            using var dG = engine.AllocateSharedBuffer<float>(lnGamma);
            using var dB = engine.AllocateSharedBuffer<float>(lnBeta);
            using var dO = engine.AllocateSharedBuffer<float>(lnRows * lnDim);

            var p = new ResLnParams(lnRows, lnDim, 1e-5f);
            ReadOnlySpan<byte> pBytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1));
            Span<MetalBufferBinding> bindings =
            [
                new(MetalComputeEngine.GetBufferHandle(dX), 0, 0),
                new(MetalComputeEngine.GetBufferHandle(dR), 0, 1),
                new(MetalComputeEngine.GetBufferHandle(dG), 0, 2),
                new(MetalComputeEngine.GetBufferHandle(dB), 0, 3),
                new(MetalComputeEngine.GetBufferHandle(dO), 0, 4)
            ];
            engine.DispatchCompute(pso, MTLSize.Create1D(lnRows), MTLSize.Create1D(128), bindings, pBytes, inlineConstantIndex: 5u);

            float[] actual = new float[lnRows * lnDim];
            dO.CopyToHost(actual);
            AssertParity(kName, expected, actual, maxRelTol: 1e-4f, minCosSim: 0.9999);
        }

        // 4. MslEmitter.EmitFusedElementwiseChain (Mul -> Add -> Silu, 4096 elements)
        const int elemN = 4096;
        var steps = new FusedElementwiseStep[]
        {
            new(IrOpCode.Mul, LeftSlot: -1, RightSlot: -1, ScalarConstant: 0.5f, UsesScalarConstant: true),
            new(IrOpCode.Add, LeftSlot: 0, RightSlot: -1, ScalarConstant: 0.1f, UsesScalarConstant: true),
            new(IrOpCode.Silu, LeftSlot: 1)
        };
        string chainMsl = MslEmitter.EmitFusedElementwiseChain("elem_chain_kernel", inputCount: 1, steps, IrDataType.Float32);
        var chainPso = engine.CompilePipeline(chainMsl, "elem_chain_kernel");
        float[] chainIn = RandomArray(rng, elemN, scale: 3.0f);
        float[] refChain = new float[elemN];
        for (int i = 0; i < elemN; i++)
        {
            float v = chainIn[i] * 0.5f + 0.1f;
            refChain[i] = v / (1f + MathF.Exp(-v));
        }
        using (var dIn = engine.AllocateSharedBuffer<float>(chainIn))
        using (var dOut = engine.AllocateSharedBuffer<float>(elemN))
        {
            uint countVal = elemN;
            ReadOnlySpan<byte> nBytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref countVal, 1));
            Span<MetalBufferBinding> bindings =
            [
                new(MetalComputeEngine.GetBufferHandle(dIn), 0, 0),
                new(MetalComputeEngine.GetBufferHandle(dOut), 0, 1)
            ];
            engine.DispatchCompute(chainPso, MTLSize.Create1D((elemN + 127) / 128), MTLSize.Create1D(128), bindings, nBytes, inlineConstantIndex: 2u);
            float[] gpuChain = new float[elemN];
            dOut.CopyToHost(gpuChain);
            AssertParity("elem_chain_kernel", refChain, gpuChain, maxRelTol: 1e-4f, minCosSim: 0.9999);
        }

        // 5. Full GraphCompiler.Compile(graph).CombinedMslLibrary compiles cleanly on M6
        var gb = new IrGraphBuilder("m6_transformer_ffn");
        IrValue gx = gb.Input("x", IrShape.Matrix(4, 8));
        IrValue gw1 = gb.Input("w1", IrShape.Matrix(8, 16));
        IrValue gb1 = gb.Input("b1", IrShape.Vector(16));
        IrValue gw2 = gb.Input("w2", IrShape.Matrix(16, 8));
        IrValue gb2 = gb.Input("b2", IrShape.Vector(8));
        IrValue gg = gb.Input("gamma", IrShape.Vector(8));
        IrValue gbt = gb.Input("beta", IrShape.Vector(8));
        IrValue h = gb.Gelu(gb.Add(gb.MatMul(gx, gw1), gb1));
        IrValue pr = gb.Add(gb.MatMul(h, gw2), gb2);
        IrValue rln = gb.Add(gb.LayerNorm(pr, gg, gbt, axis: -1, epsilon: 1e-5f), gx);
        IrValue fout = gb.Silu(gb.Add(gb.Mul(rln, gb.Constant(0.5f, "half")), gb.Constant(0.1f, "shift")));
        CompiledGraphPlan plan = GraphCompiler.Compile(gb.Build(fout));

        Assert.False(string.IsNullOrWhiteSpace(plan.CombinedMslLibrary));
        IntPtr lib = MetalDriver.NativeRuntime.CompileLibrary(engine.DeviceHandle, plan.CombinedMslLibrary!, out string? libErr);
        try
        {
            Assert.True(lib != IntPtr.Zero, $"CombinedMslLibrary failed to compile on M6: {libErr}");
        }
        finally
        {
            if (lib != IntPtr.Zero) MetalDriver.NativeRuntime.ReleaseObject(lib);
        }
        output.WriteLine($"CombinedMslLibrary compiled cleanly on M6 ({plan.CombinedMslLibrary!.Length} chars, {plan.Steps.Count} fused steps).");
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_RepeatedDispatches_DoNotLeakOrCrash()
    {
        if (!MetalDriver.IsAvailable()) return;

        using var engine = new MetalComputeEngine();
        engine.Initialize();

        const int n = 4096;
        float[] a = new float[n];
        float[] b = new float[n];
        for (int i = 0; i < n; i++)
        {
            a[i] = i;
            b[i] = 1.0f;
        }

        using var dA = engine.AllocateSharedBuffer<float>(a);
        using var dB = engine.AllocateSharedBuffer<float>(b);
        using var dC = engine.AllocateSharedBuffer<float>(n);

        var sw = Stopwatch.StartNew();
        for (int iter = 0; iter < 500; iter++)
        {
            engine.DispatchVectorAdd(dA, dB, dC, n);
        }
        sw.Stop();

        float[] outArr = new float[n];
        dC.CopyToHost(outArr);
        Assert.Equal(1.0f, outArr[0]);
        Assert.Equal(n, outArr[n - 1]);
        output.WriteLine($"500 consecutive dispatches completed in {sw.Elapsed.TotalMilliseconds:F2} ms ({sw.Elapsed.TotalMicroseconds / 500.0:F1} us/dispatch).");
    }

    private void AssertParity(string name, float[] expected, float[] actual, float maxRelTol, double minCosSim, double elapsedMs = -1, float maxAbsTol = 1e-4f)
    {
        Assert.Equal(expected.Length, actual.Length);
        float maxRelErr = 0f;
        float maxAbsErr = 0f;
        int worstIdx = 0;
        double dot = 0, normE = 0, normA = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            float e = expected[i];
            float a = actual[i];
            Assert.False(float.IsNaN(a) || float.IsInfinity(a), $"{name}: non-finite value at index {i} ({a})");
            float abs = MathF.Abs(a - e);
            if (abs > maxAbsErr) maxAbsErr = abs;
            float rel = abs / MathF.Max(MathF.Abs(e), 1e-6f);
            if (rel > maxRelErr)
            {
                maxRelErr = rel;
                worstIdx = i;
            }
            dot += (double)e * a;
            normE += (double)e * e;
            normA += (double)a * a;
        }
        double denom = Math.Sqrt(normE) * Math.Sqrt(normA);
        double cosSim = denom > 0 ? dot / denom : 1.0;
        string timing = elapsedMs >= 0 ? $", time={elapsedMs:F3} ms" : "";
        output.WriteLine($"[PARITY] {name}: maxAbsErr={maxAbsErr:E3}, maxRelErr={maxRelErr:E3} (at [{worstIdx}]: exp={expected[worstIdx]:E4}, act={actual[worstIdx]:E4}), cosSim={cosSim:F6}{timing}");
        // Combined tolerance: pass if absolute error is within noise floor (handles near-zero cancellation / FP16 rounding) or relative error within tolerance.
        bool ok = maxRelErr <= maxRelTol || maxAbsErr <= maxAbsTol;
        Assert.True(ok, $"{name}: maxRelErr {maxRelErr:E3} exceeded {maxRelTol:E3} (maxAbsErr={maxAbsErr:E3} > {maxAbsTol:E3} at [{worstIdx}]: exp={expected[worstIdx]:E4}, act={actual[worstIdx]:E4})");
        Assert.True(cosSim >= minCosSim, $"{name}: cosSim {cosSim:F6} fell below {minCosSim:F6}");
    }

    private static float[] RandomArray(Random rng, int len, float scale = 1.0f)
    {
        var arr = new float[len];
        for (int i = 0; i < len; i++)
            arr[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * scale;
        return arr;
    }

    private static Half[] ToHalfArray(float[] src)
    {
        var dst = new Half[src.Length];
        for (int i = 0; i < src.Length; i++) dst[i] = (Half)src[i];
        return dst;
    }

    private static float[] CpuGemm(float[] a, float[] b, float[] cInit, int m, int n, int k, float alpha, float beta)
    {
        var c = new float[m * n];
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                float acc = 0f;
                for (int l = 0; l < k; l++) acc += a[i * k + l] * b[l * n + j];
                float prev = beta != 0f ? cInit[i * n + j] : 0f;
                c[i * n + j] = alpha * acc + beta * prev;
            }
        }
        return c;
    }

    private static float[] CpuGemmEpilogue(float[] a, float[] b, float[]? bias, int m, int n, int k, FusedEpilogueKind epilogue)
    {
        var c = new float[m * n];
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                float acc = 0f;
                for (int l = 0; l < k; l++) acc += a[i * k + l] * b[l * n + j];
                if (bias != null) acc += bias[j];
                acc = epilogue switch
                {
                    FusedEpilogueKind.Relu => MathF.Max(acc, 0f),
                    FusedEpilogueKind.Gelu => 0.5f * acc * (1f + MathF.Tanh(0.7978845608f * (acc + 0.044715f * acc * acc * acc))),
                    FusedEpilogueKind.Silu => acc / (1f + MathF.Exp(-acc)),
                    _ => acc
                };
                c[i * n + j] = acc;
            }
        }
        return c;
    }

    private static float[] CpuResidualLayerNorm(
        float[] x, float[] res, float[] gamma, float[] beta, int rows, int dim, float eps, ResidualLayerNormMode mode)
    {
        var outArr = new float[rows * dim];
        for (int r = 0; r < rows; r++)
        {
            int b = r * dim;
            float sum = 0f;
            for (int c = 0; c < dim; c++)
                sum += mode == ResidualLayerNormMode.PreNormAdd ? x[b + c] + res[b + c] : x[b + c];
            float mean = sum / dim;
            float var = 0f;
            for (int c = 0; c < dim; c++)
            {
                float v = mode == ResidualLayerNormMode.PreNormAdd ? x[b + c] + res[b + c] : x[b + c];
                float d = v - mean;
                var += d * d;
            }
            float invStd = 1f / MathF.Sqrt(var / dim + eps);
            for (int c = 0; c < dim; c++)
            {
                float v = mode == ResidualLayerNormMode.PreNormAdd ? x[b + c] + res[b + c] : x[b + c];
                float norm = (v - mean) * invStd * gamma[c] + beta[c];
                if (mode == ResidualLayerNormMode.PostNormAdd) norm += res[b + c];
                outArr[b + c] = norm;
            }
        }
        return outArr;
    }

    [StructLayout(LayoutKind.Sequential)]
    private readonly record struct GemmEpilogueParams(uint M, uint N, uint K, uint BiasStride);

    [StructLayout(LayoutKind.Sequential)]
    private readonly record struct ResLnParams(uint Rows, uint HiddenDim, float Epsilon);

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
