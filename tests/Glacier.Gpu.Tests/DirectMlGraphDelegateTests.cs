using System;
using System.Collections.Generic;
using Glacier.Gpu.Common;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;
using Xunit;

namespace Glacier.Gpu.Tests;

public class DirectMlGraphDelegateTests
{
    [Fact]
    public void AdapterSelection_PrefersNpuFirstAndSupportsGpuOnlyOrExplicitIndex()
    {
        var adapters = new List<DirectMlDriver.DxgiAdapterInfo>
        {
            new() { Index = 0, Description = "Intel(R) Arc(TM) Graphics", VendorId = 0x8086, IsIntegrated = true, IsNpu = false },
            new() { Index = 1, Description = "Intel(R) AI Boost NPU", VendorId = 0x8086, IsIntegrated = true, IsNpu = true },
            new() { Index = 2, Description = "Qualcomm(R) Hexagon(TM) NPU", VendorId = 0x5143, IsIntegrated = true, IsNpu = true }
        };

        Assert.True(DirectMlDriver.IsNpuDescription("Intel(R) AI Boost"));
        Assert.True(DirectMlDriver.IsNpuDescription("AMD Ryzen AI XDNA NPU"));
        Assert.False(DirectMlDriver.IsNpuDescription("NVIDIA GeForce RTX 4090"));

        var npuFirst = DirectMlDriver.SelectAdapter(adapters, DirectMlAdapterPreference.AutoNpuFirst);
        Assert.NotNull(npuFirst);
        Assert.True(npuFirst!.IsNpu);
        Assert.Equal(1, npuFirst.Index);

        var gpuOnly = DirectMlDriver.SelectAdapter(adapters, DirectMlAdapterPreference.GpuOnly);
        Assert.NotNull(gpuOnly);
        Assert.False(gpuOnly!.IsNpu);
        Assert.Equal(0, gpuOnly.Index);

        var explicitNpu = DirectMlDriver.SelectAdapter(adapters, DirectMlAdapterPreference.ExplicitIndex, explicitIndex: 2);
        Assert.NotNull(explicitNpu);
        Assert.Equal("Qualcomm(R) Hexagon(TM) NPU", explicitNpu!.Description);

        using var npuDelegate = new DirectMlGraphDelegate(
            DirectMlAdapterPreference.NpuOnly,
            allowSoftwareFallback: true,
            overrideAdapters: adapters,
            overrideDirectMlAvailable: true);
        // Honest reporting: native IDMLDevice1 execution is not yet wired, so managed fallback is reported.
        Assert.Equal(DirectMlExecutionMode.SoftwareFallback, npuDelegate.ExecutionMode);
        Assert.False(npuDelegate.IsHardwareAccelerated);
        Assert.Equal(GpuDeviceType.DirectMlNpu, npuDelegate.TargetDeviceType);

        Assert.Throws<NotSupportedException>(() =>
            new DirectMlGraphDelegate(
                DirectMlAdapterPreference.NpuOnly,
                allowSoftwareFallback: false,
                overrideAdapters: adapters,
                overrideDirectMlAvailable: true));
    }

    [Fact]
    public void GraphDelegate_GracefullyFallsBackWhenDirectMlDllAbsent()
    {
        using var delegateObj = new DirectMlGraphDelegate(
            DirectMlAdapterPreference.AutoNpuFirst,
            allowSoftwareFallback: true,
            overrideAdapters: [],
            overrideDirectMlAvailable: false);

        Assert.Equal(DirectMlExecutionMode.SoftwareFallback, delegateObj.ExecutionMode);
        Assert.False(delegateObj.IsHardwareAccelerated);

        Assert.Throws<PlatformNotSupportedException>(() =>
            new DirectMlGraphDelegate(
                DirectMlAdapterPreference.AutoNpuFirst,
                allowSoftwareFallback: false,
                overrideAdapters: [],
                overrideDirectMlAvailable: false));
    }

    [Fact]
    public void GraphBuilderAndExecute_GemmAddReluAndConvGelu_ProduceExactOutputs()
    {
        var graph = DirectMlGraphDelegate.CreateBuilder()
            .AddInput("x", 2, 3)
            .AddInput("w", 3, 2)
            .AddInput("bias", 2)
            .AddGemm("x", "w", "gemm_out")
            .AddElementWiseAdd("gemm_out", "bias", "biased")
            .AddActivationRelu("biased", "relu_out")
            .Build("relu_out");

        using var dml = new DirectMlGraphDelegate(allowSoftwareFallback: true, overrideDirectMlAvailable: false);
        using var compiled = dml.Compile(graph);

        var outputs = compiled.Execute(new Dictionary<string, float[]>
        {
            ["x"] = [1f, 2f, -3f, -4f, 0f, 1f],
            ["w"] = [2f, -1f, 0f, 3f, 1f, 2f],
            ["bias"] = [1f, -5f]
        });

        // Row 0: [1*2 + 2*0 + (-3)*1 + 1, 1*(-1) + 2*3 + (-3)*2 - 5] = [0, -6] -> ReLU -> [0, 0]
        // Row 1: [-4*2 + 0 + 1*1 + 1, -4*(-1) + 0 + 1*2 - 5] = [-6, 1] -> ReLU -> [0, 1]
        Assert.Equal([0f, 0f, 0f, 1f], outputs["relu_out"]);

        // Convolution + GELU graph (1x1x3x3 input, 1x1x2x2 filter, pad=0, stride=1)
        var convGraph = DirectMlGraphDelegate.CreateBuilder()
            .AddInput("img", 1, 1, 3, 3)
            .AddInput("filt", 1, 1, 2, 2)
            .AddInput("cbias", 1)
            .AddConvolution("img", "filt", "conv", bias: "cbias", strideH: 1, strideW: 1, padH: 0, padW: 0)
            .AddActivationGelu("conv", "out")
            .Build("conv", "out");

        using var compiledConv = dml.Compile(convGraph);
        var convRes = compiledConv.Execute(new Dictionary<string, float[]>
        {
            ["img"] = [1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f, 9f],
            ["filt"] = [1f, 0f, 0f, 1f],
            ["cbias"] = [-6f]
        });

        // Top-left 2x2: 1 + 5 - 6 = 0 -> GELU(0) = 0
        // Top-right 2x2: 2 + 6 - 6 = 2 -> GELU(2) ~ 1.9545
        Assert.Equal(0.0f, convRes["conv"][0], precision: 5);
        Assert.Equal(2.0f, convRes["conv"][1], precision: 5);
        Assert.Equal(0.0f, convRes["out"][0], precision: 5);
        Assert.True(convRes["out"][1] > 1.9f && convRes["out"][1] < 2.0f);
    }

    [Fact]
    public void GraphBuilder_RejectsInvalidShapes()
    {
        var b1 = DirectMlGraphDelegate.CreateBuilder().AddInput("a", 2, 3).AddInput("b", 4, 2);
        Assert.Throws<InvalidOperationException>(() => b1.AddGemm("a", "b", "c"));

        var b2 = DirectMlGraphDelegate.CreateBuilder().AddInput("img", 1, 3, 4, 4).AddInput("f", 2, 2, 3, 3);
        Assert.Throws<InvalidOperationException>(() => b2.AddConvolution("img", "f", "out", groups: 1));
    }
}
