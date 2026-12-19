// <copyright file="DirectMlGraphDelegate.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

using System;
using System.Collections.Generic;
using Glacier.Gpu.Common;
using Glacier.Gpu.Drivers;

namespace Glacier.Gpu.Engines;

/// <summary>
/// Supported DirectML graph operator primitives.
/// </summary>
public enum DirectMlOpType
{
    Gemm = 0,
    Convolution = 1,
    ElementWiseAdd = 2,
    ActivationRelu = 3,
    ActivationGelu = 4
}

/// <summary>
/// Execution path selected by <see cref="DirectMlGraphDelegate"/>.
/// </summary>
public enum DirectMlExecutionMode
{
    HardwareDirectMl = 0,
    SoftwareFallback = 1
}

/// <summary>
/// Tensor element data type for DirectML graph descriptors.
/// </summary>
public enum DirectMlDataType
{
    Float32 = 0,
    Float16 = 1,
    Int8 = 2,
    UInt8 = 3
}

/// <summary>
/// Tensor descriptor in a DirectML operator graph.
/// </summary>
public sealed record DirectMlTensorDesc(string Name, int[] Shape, DirectMlDataType DataType = DirectMlDataType.Float32)
{
    public int ElementCount
    {
        get
        {
            if (Shape.Length == 0) return 0;
            int total = 1;
            for (int i = 0; i < Shape.Length; i++)
                total = checked(total * Shape[i]);
            return total;
        }
    }
}

/// <summary>
/// Attributes for a DirectML GEMM node (<c>C = alpha * op(A) * op(B) + beta * C</c>).
/// </summary>
public sealed record DirectMlGemmAttributes(float Alpha = 1.0f, float Beta = 1.0f, bool TransA = false, bool TransB = false);

/// <summary>
/// Attributes for a DirectML 2D NCHW convolution node.
/// </summary>
public sealed record DirectMlConvolutionAttributes(
    int StrideH = 1,
    int StrideW = 1,
    int PadH = 0,
    int PadW = 0,
    int DilationH = 1,
    int DilationW = 1,
    int Groups = 1);

/// <summary>
/// Immutable node in a DirectML operator graph.
/// </summary>
public sealed record DirectMlGraphNode(
    string NodeId,
    DirectMlOpType OpType,
    IReadOnlyList<string> Inputs,
    string Output,
    DirectMlGemmAttributes? Gemm = null,
    DirectMlConvolutionAttributes? Convolution = null);

/// <summary>
/// Validated DirectML DAG definition produced by <see cref="DirectMlGraphBuilder"/>.
/// </summary>
public sealed class DirectMlGraphDefinition
{
    public IReadOnlyDictionary<string, DirectMlTensorDesc> Tensors { get; }
    public IReadOnlyList<string> InputNames { get; }
    public IReadOnlyList<string> OutputNames { get; }
    public IReadOnlyList<DirectMlGraphNode> Nodes { get; }

    internal DirectMlGraphDefinition(
        IReadOnlyDictionary<string, DirectMlTensorDesc> tensors,
        IReadOnlyList<string> inputNames,
        IReadOnlyList<string> outputNames,
        IReadOnlyList<DirectMlGraphNode> nodes)
    {
        Tensors = tensors;
        InputNames = inputNames;
        OutputNames = outputNames;
        Nodes = nodes;
    }
}

/// <summary>
/// Fluent builder for constructing validated DirectML operator graphs
/// (<c>GEMM</c>, <c>Convolution</c>, <c>ElementWiseAdd</c>, <c>ActivationRelu</c>, <c>ActivationGelu</c>).
/// </summary>
public sealed class DirectMlGraphBuilder
{
    private readonly Dictionary<string, DirectMlTensorDesc> _tensors = new(StringComparer.Ordinal);
    private readonly List<string> _inputs = [];
    private readonly List<DirectMlGraphNode> _nodes = [];
    private int _nodeCounter;

    public DirectMlGraphBuilder AddInput(string name, params int[] shape)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentNullException.ThrowIfNull(shape);
        if (shape.Length == 0)
            throw new ArgumentException("Tensor shape must have at least one dimension.", nameof(shape));
        for (int i = 0; i < shape.Length; i++)
        {
            if (shape[i] <= 0)
                throw new ArgumentOutOfRangeException(nameof(shape), "All tensor dimensions must be positive.");
        }
        if (_tensors.ContainsKey(name))
            throw new ArgumentException($"Tensor '{name}' is already registered.", nameof(name));

        _tensors[name] = new DirectMlTensorDesc(name, [.. shape]);
        _inputs.Add(name);
        return this;
    }

    public DirectMlGraphBuilder AddGemm(
        string a,
        string b,
        string output,
        string? bias = null,
        float alpha = 1.0f,
        float beta = 1.0f,
        bool transA = false,
        bool transB = false)
    {
        var descA = RequireTensor(a);
        var descB = RequireTensor(b);
        EnsureNewOutput(output);

        if (descA.Shape.Length != 2 || descB.Shape.Length != 2)
            throw new InvalidOperationException("DirectML GEMM requires 2D tensors [M, K] and [K, N].");

        int m = transA ? descA.Shape[1] : descA.Shape[0];
        int kA = transA ? descA.Shape[0] : descA.Shape[1];
        int kB = transB ? descB.Shape[1] : descB.Shape[0];
        int n = transB ? descB.Shape[0] : descB.Shape[1];

        if (kA != kB)
            throw new InvalidOperationException($"GEMM inner dimensions mismatch: K_A={kA} vs K_B={kB}.");

        var inputs = new List<string>(3) { a, b };
        if (bias != null)
        {
            var descBias = RequireTensor(bias);
            if (!(descBias.Shape.Length == 1 && (descBias.Shape[0] == n || descBias.Shape[0] == 1)) &&
                !(descBias.Shape.Length == 2 && descBias.Shape[0] == m && descBias.Shape[1] == n))
            {
                throw new InvalidOperationException($"GEMM bias shape [{string.Join(',', descBias.Shape)}] incompatible with output [{m},{n}].");
            }
            inputs.Add(bias);
        }

        _tensors[output] = new DirectMlTensorDesc(output, [m, n]);
        _nodes.Add(new DirectMlGraphNode(
            $"gemm_{_nodeCounter++}",
            DirectMlOpType.Gemm,
            inputs,
            output,
            Gemm: new DirectMlGemmAttributes(alpha, beta, transA, transB)));
        return this;
    }

    public DirectMlGraphBuilder AddConvolution(
        string input,
        string filter,
        string output,
        string? bias = null,
        int strideH = 1,
        int strideW = 1,
        int padH = 0,
        int padW = 0,
        int dilationH = 1,
        int dilationW = 1,
        int groups = 1)
    {
        if (strideH <= 0 || strideW <= 0)
            throw new ArgumentOutOfRangeException(nameof(strideH), "Convolution strides must be positive.");
        if (padH < 0 || padW < 0)
            throw new ArgumentOutOfRangeException(nameof(padH), "Convolution padding must be non-negative.");
        if (dilationH <= 0 || dilationW <= 0)
            throw new ArgumentOutOfRangeException(nameof(dilationH), "Convolution dilations must be positive.");
        if (groups <= 0)
            throw new ArgumentOutOfRangeException(nameof(groups), "Convolution groups must be positive.");

        var descIn = RequireTensor(input);
        var descF = RequireTensor(filter);
        EnsureNewOutput(output);

        if (descIn.Shape.Length != 4 || descF.Shape.Length != 4)
            throw new InvalidOperationException("DirectML Convolution requires 4D NCHW input [N, C, H, W] and filter [M, C/groups, kH, kW].");

        int n = descIn.Shape[0];
        int cIn = descIn.Shape[1];
        int hIn = descIn.Shape[2];
        int wIn = descIn.Shape[3];

        int cOut = descF.Shape[0];
        int fCin = descF.Shape[1];
        int kH = descF.Shape[2];
        int kW = descF.Shape[3];

        if (cIn % groups != 0 || cOut % groups != 0)
            throw new InvalidOperationException($"Channels ({cIn}, {cOut}) must be divisible by groups={groups}.");
        if (fCin != cIn / groups)
            throw new InvalidOperationException($"Filter channel count {fCin} must equal C_in / groups ({cIn / groups}).");

        int effKH = dilationH * (kH - 1) + 1;
        int effKW = dilationW * (kW - 1) + 1;
        int hOut = (hIn + 2 * padH - effKH) / strideH + 1;
        int wOut = (wIn + 2 * padW - effKW) / strideW + 1;
        if (hOut <= 0 || wOut <= 0)
            throw new InvalidOperationException($"Invalid convolution output spatial dimensions ({hOut}x{wOut}).");

        var inputs = new List<string>(3) { input, filter };
        if (bias != null)
        {
            var descBias = RequireTensor(bias);
            if (descBias.Shape.Length != 1 || descBias.Shape[0] != cOut)
                throw new InvalidOperationException($"Convolution bias must be 1D with length C_out={cOut}.");
            inputs.Add(bias);
        }

        _tensors[output] = new DirectMlTensorDesc(output, [n, cOut, hOut, wOut]);
        _nodes.Add(new DirectMlGraphNode(
            $"conv_{_nodeCounter++}",
            DirectMlOpType.Convolution,
            inputs,
            output,
            Convolution: new DirectMlConvolutionAttributes(strideH, strideW, padH, padW, dilationH, dilationW, groups)));
        return this;
    }

    public DirectMlGraphBuilder AddElementWiseAdd(string a, string b, string output)
    {
        var descA = RequireTensor(a);
        var descB = RequireTensor(b);
        EnsureNewOutput(output);

        int[] outShape = ResolveBroadcastShape(descA.Shape, descB.Shape);
        _tensors[output] = new DirectMlTensorDesc(output, outShape);
        _nodes.Add(new DirectMlGraphNode(
            $"add_{_nodeCounter++}",
            DirectMlOpType.ElementWiseAdd,
            [a, b],
            output));
        return this;
    }

    public DirectMlGraphBuilder AddActivationRelu(string input, string output)
    {
        var descIn = RequireTensor(input);
        EnsureNewOutput(output);
        _tensors[output] = new DirectMlTensorDesc(output, [.. descIn.Shape]);
        _nodes.Add(new DirectMlGraphNode(
            $"relu_{_nodeCounter++}",
            DirectMlOpType.ActivationRelu,
            [input],
            output));
        return this;
    }

    public DirectMlGraphBuilder AddActivationGelu(string input, string output)
    {
        var descIn = RequireTensor(input);
        EnsureNewOutput(output);
        _tensors[output] = new DirectMlTensorDesc(output, [.. descIn.Shape]);
        _nodes.Add(new DirectMlGraphNode(
            $"gelu_{_nodeCounter++}",
            DirectMlOpType.ActivationGelu,
            [input],
            output));
        return this;
    }

    public DirectMlGraphDefinition Build(params string[] outputNames)
    {
        if (_nodes.Count == 0)
            throw new InvalidOperationException("Cannot build an empty DirectML operator graph.");

        string[] outputs;
        if (outputNames == null || outputNames.Length == 0)
        {
            outputs = [_nodes[^1].Output];
        }
        else
        {
            outputs = new string[outputNames.Length];
            for (int i = 0; i < outputNames.Length; i++)
            {
                RequireTensor(outputNames[i]);
                outputs[i] = outputNames[i];
            }
        }

        return new DirectMlGraphDefinition(
            new Dictionary<string, DirectMlTensorDesc>(_tensors, StringComparer.Ordinal),
            [.. _inputs],
            outputs,
            [.. _nodes]);
    }

    private DirectMlTensorDesc RequireTensor(string name)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        if (!_tensors.TryGetValue(name, out var desc))
            throw new InvalidOperationException($"Referenced tensor '{name}' is not defined in the graph.");
        return desc;
    }

    private void EnsureNewOutput(string output)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(output);
        if (_tensors.ContainsKey(output))
            throw new InvalidOperationException($"Output tensor '{output}' is already defined (SSA required).");
    }

    private static int[] ResolveBroadcastShape(int[] a, int[] b)
    {
        int maxRank = Math.Max(a.Length, b.Length);
        int[] result = new int[maxRank];
        for (int i = 0; i < maxRank; i++)
        {
            int da = i < maxRank - a.Length ? 1 : a[i - (maxRank - a.Length)];
            int db = i < maxRank - b.Length ? 1 : b[i - (maxRank - b.Length)];
            if (da != db && da != 1 && db != 1)
                throw new InvalidOperationException($"Cannot broadcast shapes [{string.Join(',', a)}] and [{string.Join(',', b)}].");
            result[i] = Math.Max(da, db);
        }
        return result;
    }
}

/// <summary>
/// Compiled DirectML operator graph ready for execution on hardware NPU/GPU or safe software fallback.
/// </summary>
public sealed class CompiledDirectMlGraph : IDisposable
{
    private bool _disposed;

    public DirectMlGraphDefinition Definition { get; }
    public DirectMlExecutionMode ExecutionMode { get; }
    public DirectMlDriver.DxgiAdapterInfo? SelectedAdapter { get; }
    public GpuDeviceType TargetDeviceType { get; }
    public bool IsDisposed => _disposed;

    internal CompiledDirectMlGraph(
        DirectMlGraphDefinition definition,
        DirectMlExecutionMode executionMode,
        DirectMlDriver.DxgiAdapterInfo? selectedAdapter,
        GpuDeviceType targetDeviceType)
    {
        Definition = definition;
        ExecutionMode = executionMode;
        SelectedAdapter = selectedAdapter;
        TargetDeviceType = targetDeviceType;
    }

    /// <summary>
    /// Executes the compiled DirectML operator graph against the provided input buffers.
    /// </summary>
    public Dictionary<string, float[]> Execute(IReadOnlyDictionary<string, float[]> inputs)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(inputs);

        var env = new Dictionary<string, float[]>(StringComparer.Ordinal);
        foreach (string inputName in Definition.InputNames)
        {
            if (!inputs.TryGetValue(inputName, out var buf) || buf == null)
                throw new KeyNotFoundException($"Missing required graph input tensor '{inputName}'.");

            var desc = Definition.Tensors[inputName];
            if (desc.DataType != DirectMlDataType.Float32)
                throw new NotSupportedException($"Managed DirectML fallback supports Float32 tensors only; got {desc.DataType} for '{inputName}'.");
            if (buf.Length != desc.ElementCount)
                throw new ArgumentException($"Input '{inputName}' length {buf.Length} does not match expected {desc.ElementCount}.", nameof(inputs));

            env[inputName] = buf;
        }

        for (int i = 0; i < Definition.Nodes.Count; i++)
        {
            var node = Definition.Nodes[i];
            var outDesc = Definition.Tensors[node.Output];
            if (outDesc.DataType != DirectMlDataType.Float32)
                throw new NotSupportedException($"Managed DirectML fallback supports Float32 tensors only; got {outDesc.DataType} for '{node.Output}'.");
            env[node.Output] = ExecuteNode(node, outDesc, env, Definition.Tensors);
        }

        var results = new Dictionary<string, float[]>(Definition.OutputNames.Count, StringComparer.Ordinal);
        foreach (string outName in Definition.OutputNames)
        {
            results[outName] = env[outName];
        }
        return results;
    }

    public void Dispose()
    {
        _disposed = true;
    }

    private static float[] ExecuteNode(
        DirectMlGraphNode node,
        DirectMlTensorDesc outDesc,
        Dictionary<string, float[]> env,
        IReadOnlyDictionary<string, DirectMlTensorDesc> tensors)
    {
        return node.OpType switch
        {
            DirectMlOpType.Gemm => ExecuteGemm(node, env, tensors),
            DirectMlOpType.Convolution => ExecuteConvolution(node, outDesc, env, tensors),
            DirectMlOpType.ElementWiseAdd => ExecuteElementWiseAdd(node, outDesc, env, tensors),
            DirectMlOpType.ActivationRelu => ExecuteRelu(env[node.Inputs[0]]),
            DirectMlOpType.ActivationGelu => ExecuteGelu(env[node.Inputs[0]]),
            _ => throw new NotSupportedException($"Unsupported DirectML operator '{node.OpType}'.")
        };
    }

    private static float[] ExecuteGemm(
        DirectMlGraphNode node,
        Dictionary<string, float[]> env,
        IReadOnlyDictionary<string, DirectMlTensorDesc> tensors)
    {
        var attrs = node.Gemm ?? new DirectMlGemmAttributes();
        var descA = tensors[node.Inputs[0]];
        var descB = tensors[node.Inputs[1]];
        float[] a = env[node.Inputs[0]];
        float[] b = env[node.Inputs[1]];
        float[]? bias = node.Inputs.Count > 2 ? env[node.Inputs[2]] : null;
        int[]? biasShape = node.Inputs.Count > 2 ? tensors[node.Inputs[2]].Shape : null;

        int rowsA = descA.Shape[0];
        int colsA = descA.Shape[1];
        int rowsB = descB.Shape[0];
        int colsB = descB.Shape[1];

        int m = attrs.TransA ? colsA : rowsA;
        int k = attrs.TransA ? rowsA : colsA;
        int n = attrs.TransB ? rowsB : colsB;

        float[] c = new float[m * n];
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                double sum = 0.0;
                for (int p = 0; p < k; p++)
                {
                    float va = attrs.TransA ? a[p * colsA + i] : a[i * colsA + p];
                    float vb = attrs.TransB ? b[j * colsB + p] : b[p * colsB + j];
                    sum += (double)va * vb;
                }

                float acc = (float)(attrs.Alpha * sum);
                if (bias != null && biasShape != null)
                {
                    float bv = biasShape.Length == 1
                        ? (biasShape[0] == 1 ? bias[0] : bias[j])
                        : bias[i * n + j];
                    acc += attrs.Beta * bv;
                }
                c[i * n + j] = acc;
            }
        }
        return c;
    }

    private static float[] ExecuteConvolution(
        DirectMlGraphNode node,
        DirectMlTensorDesc outDesc,
        Dictionary<string, float[]> env,
        IReadOnlyDictionary<string, DirectMlTensorDesc> tensors)
    {
        var attrs = node.Convolution ?? new DirectMlConvolutionAttributes();
        var inShape = tensors[node.Inputs[0]].Shape;
        var fShape = tensors[node.Inputs[1]].Shape;
        float[] input = env[node.Inputs[0]];
        float[] filter = env[node.Inputs[1]];
        float[]? bias = node.Inputs.Count > 2 ? env[node.Inputs[2]] : null;

        int batch = inShape[0];
        int cIn = inShape[1];
        int hIn = inShape[2];
        int wIn = inShape[3];

        int cOut = fShape[0];
        int cInPerGroup = fShape[1];
        int kH = fShape[2];
        int kW = fShape[3];

        int hOut = outDesc.Shape[2];
        int wOut = outDesc.Shape[3];
        int cOutPerGroup = cOut / attrs.Groups;

        float[] output = new float[outDesc.ElementCount];
        for (int n = 0; n < batch; n++)
        {
            for (int m = 0; m < cOut; m++)
            {
                int group = m / cOutPerGroup;
                int cStart = group * cInPerGroup;
                float biasVal = bias != null ? bias[m] : 0.0f;

                for (int oh = 0; oh < hOut; oh++)
                {
                    for (int ow = 0; ow < wOut; ow++)
                    {
                        double sum = biasVal;
                        for (int c = 0; c < cInPerGroup; c++)
                        {
                            int ic = cStart + c;
                            for (int kh = 0; kh < kH; kh++)
                            {
                                int ih = oh * attrs.StrideH - attrs.PadH + kh * attrs.DilationH;
                                if ((uint)ih >= (uint)hIn) continue;

                                for (int kw = 0; kw < kW; kw++)
                                {
                                    int iw = ow * attrs.StrideW - attrs.PadW + kw * attrs.DilationW;
                                    if ((uint)iw >= (uint)wIn) continue;

                                    int inIdx = ((n * cIn + ic) * hIn + ih) * wIn + iw;
                                    int fIdx = ((m * cInPerGroup + c) * kH + kh) * kW + kw;
                                    sum += (double)input[inIdx] * filter[fIdx];
                                }
                            }
                        }

                        int outIdx = ((n * cOut + m) * hOut + oh) * wOut + ow;
                        output[outIdx] = (float)sum;
                    }
                }
            }
        }
        return output;
    }

    private static float[] ExecuteElementWiseAdd(
        DirectMlGraphNode node,
        DirectMlTensorDesc outDesc,
        Dictionary<string, float[]> env,
        IReadOnlyDictionary<string, DirectMlTensorDesc> tensors)
    {
        float[] a = env[node.Inputs[0]];
        float[] b = env[node.Inputs[1]];
        int[] shapeA = tensors[node.Inputs[0]].Shape;
        int[] shapeB = tensors[node.Inputs[1]].Shape;
        int[] outShape = outDesc.Shape;

        float[] output = new float[outDesc.ElementCount];
        if (a.Length == output.Length && b.Length == output.Length)
        {
            for (int i = 0; i < output.Length; i++)
                output[i] = a[i] + b[i];
            return output;
        }

        int[] stridesOut = ComputeStrides(outShape);
        int[] stridesA = ComputeBroadcastStrides(shapeA, outShape.Length);
        int[] stridesB = ComputeBroadcastStrides(shapeB, outShape.Length);

        for (int idx = 0; idx < output.Length; idx++)
        {
            int rem = idx;
            int idxA = 0;
            int idxB = 0;
            for (int d = 0; d < outShape.Length; d++)
            {
                int coord = rem / stridesOut[d];
                rem %= stridesOut[d];
                idxA += coord * stridesA[d];
                idxB += coord * stridesB[d];
            }
            output[idx] = a[idxA] + b[idxB];
        }
        return output;
    }

    private static int[] ComputeStrides(int[] shape)
    {
        int[] strides = new int[shape.Length];
        int s = 1;
        for (int d = shape.Length - 1; d >= 0; d--)
        {
            strides[d] = s;
            s *= shape[d];
        }
        return strides;
    }

    private static int[] ComputeBroadcastStrides(int[] shape, int targetRank)
    {
        int[] result = new int[targetRank];
        int[] rawStrides = ComputeStrides(shape);
        int offset = targetRank - shape.Length;
        for (int d = 0; d < shape.Length; d++)
        {
            result[offset + d] = shape[d] == 1 ? 0 : rawStrides[d];
        }
        return result;
    }

    private static float[] ExecuteRelu(float[] input)
    {
        float[] output = new float[input.Length];
        for (int i = 0; i < input.Length; i++)
            output[i] = input[i] > 0.0f ? input[i] : 0.0f;
        return output;
    }

    private static float[] ExecuteGelu(float[] input)
    {
        const float kSqrt2OverPi = 0.7978845608f;
        float[] output = new float[input.Length];
        for (int i = 0; i < input.Length; i++)
        {
            float x = input[i];
            float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
            output[i] = 0.5f * x * (1.0f + MathF.Tanh(inner));
        }
        return output;
    }
}

/// <summary>
/// DirectML NPU / GPU operator graph compiler and execution delegate with graceful fallback
/// when <c>DirectML.dll</c> or a hardware adapter is absent.
/// </summary>
public sealed class DirectMlGraphDelegate : IDisposable
{
    private readonly bool _allowSoftwareFallback;
    private readonly bool _isHardwareAvailable;
    private readonly DirectMlDriver.DxgiAdapterInfo? _selectedAdapter;
    private readonly GpuDeviceType _targetDeviceType;
    private bool _disposed;

    public DirectMlExecutionMode ExecutionMode { get; }
    public DirectMlDriver.DxgiAdapterInfo? SelectedAdapter => _selectedAdapter;
    public GpuDeviceType TargetDeviceType => _targetDeviceType;
    /// <summary>Gets whether execution runs on native DirectML hardware. Currently <c>false</c> because graph operators run on the managed fallback.</summary>
    public bool IsHardwareAccelerated => false;

    public DirectMlGraphDelegate(
        DirectMlAdapterPreference preference = DirectMlAdapterPreference.AutoNpuFirst,
        int adapterIndex = -1,
        bool allowSoftwareFallback = true,
        IReadOnlyList<DirectMlDriver.DxgiAdapterInfo>? overrideAdapters = null,
        bool? overrideDirectMlAvailable = null)
    {
        _allowSoftwareFallback = allowSoftwareFallback;
        bool nativeAvailable = overrideDirectMlAvailable ?? DirectMlDriver.IsAvailable();
        var adapters = overrideAdapters ?? DirectMlDriver.GetAdapters();
        _selectedAdapter = DirectMlDriver.SelectAdapter(adapters, preference, adapterIndex);

        _isHardwareAvailable = nativeAvailable && _selectedAdapter != null;
        if (!_allowSoftwareFallback)
        {
            if (!_isHardwareAvailable)
                throw new PlatformNotSupportedException("DirectML runtime or compatible NPU/GPU adapter is unavailable.");
            throw new NotSupportedException("Native DirectML IDMLDevice1 graph execution is not yet implemented; pass allowSoftwareFallback: true to run the managed fallback.");
        }

        // Report SoftwareFallback honestly until native IDMLCompiledOperator dispatch replaces the managed C# loops.
        ExecutionMode = DirectMlExecutionMode.SoftwareFallback;

        _targetDeviceType = ResolveDeviceType(_selectedAdapter);
    }

    public static DirectMlGraphBuilder CreateBuilder() => new();

    public CompiledDirectMlGraph Compile(DirectMlGraphDefinition graph)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(graph);

        return new CompiledDirectMlGraph(graph, ExecutionMode, _selectedAdapter, _targetDeviceType);
    }

    private static GpuDeviceType ResolveDeviceType(DirectMlDriver.DxgiAdapterInfo? adapter)
    {
        if (adapter == null) return GpuDeviceType.DirectMlGeneric;
        if (adapter.IsNpu) return GpuDeviceType.DirectMlNpu;
        if (adapter.IsIntel) return adapter.IsIntegrated ? GpuDeviceType.IntelIntegrated : GpuDeviceType.IntelDiscrete;
        if (adapter.IsAmd) return adapter.IsIntegrated ? GpuDeviceType.AmdIntegratedApu : GpuDeviceType.AmdDiscrete;
        if (adapter.IsNvidia) return GpuDeviceType.NvidiaDiscrete;
        return GpuDeviceType.DirectMlGeneric;
    }

    public void Dispose()
    {
        _disposed = true;
    }
}
