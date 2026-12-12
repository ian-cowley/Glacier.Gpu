// <copyright file="DirectMlEngine.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

using System;
using System.Collections.Generic;
using Glacier.Gpu.Common;
using Glacier.Gpu.Drivers;

namespace Glacier.Gpu.Engines;

/// <summary>
/// Windows DirectML NPU / GPU compute execution engine with <see cref="DirectMlGraphDelegate"/>
/// operator graph compilation and graceful software fallback when <c>DirectML.dll</c> is absent.
/// </summary>
public sealed class DirectMlEngine : IGpuEngine
{
    private readonly int _targetAdapterIndex;
    private readonly DirectMlAdapterPreference _preference;
    private readonly bool _allowSoftwareFallback;
    private DirectMlGraphDelegate? _graphDelegate;
    private GpuDeviceInfo? _deviceInfo;
    private bool _initialized;
    private bool _disposed;

    public GpuDeviceInfo DeviceInfo => _deviceInfo ?? throw new InvalidOperationException("Engine not initialized.");
    public bool IsInitialized => _initialized && !_disposed;
    public DirectMlExecutionMode ExecutionMode => _graphDelegate?.ExecutionMode ?? DirectMlExecutionMode.SoftwareFallback;

    public DirectMlEngine(int adapterIndex = -1)
        : this(adapterIndex, DirectMlAdapterPreference.AutoNpuFirst, allowSoftwareFallback: false)
    {
    }

    public DirectMlEngine(
        int adapterIndex,
        DirectMlAdapterPreference preference,
        bool allowSoftwareFallback = false)
    {
        _targetAdapterIndex = adapterIndex;
        _preference = preference;
        _allowSoftwareFallback = allowSoftwareFallback;
    }

    public void Initialize()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_initialized) return;

        bool dmlAvailable = DirectMlDriver.IsAvailable();
        var adapters = DirectMlDriver.GetAdapters();

        if (!dmlAvailable && !_allowSoftwareFallback)
            throw new PlatformNotSupportedException("DirectML or DirectX 12 runtime (DirectML.dll / d3d12.dll) is not available on this system.");

        if (adapters.Count == 0 && !_allowSoftwareFallback)
            throw new PlatformNotSupportedException("No compatible hardware DirectX 12 display or NPU adapter found on this system.");

        var selected = DirectMlDriver.SelectAdapter(adapters, _preference, _targetAdapterIndex);
        if (selected == null && !_allowSoftwareFallback)
            throw new PlatformNotSupportedException($"No DirectML adapter matched preference '{_preference}' (index={_targetAdapterIndex}).");

        _graphDelegate = new DirectMlGraphDelegate(
            _preference,
            _targetAdapterIndex,
            _allowSoftwareFallback,
            adapters,
            dmlAvailable);

        if (selected == null)
        {
            _deviceInfo = new GpuDeviceInfo(
                DeviceName: "DirectML Software Fallback Delegate",
                DeviceType: GpuDeviceType.DirectMlGeneric,
                Architecture: "DirectML Graph Delegate (Software Fallback)",
                ComputeUnitsOrSms: Environment.ProcessorCount,
                TotalMemoryBytes: 0,
                IsUnifiedMemory: true,
                SupportsPersistentRingBuffer: false
            );
            _initialized = true;
            return;
        }

        string desc = selected.Description;
        string lower = desc.ToLowerInvariant();
        GpuDeviceType devType;
        string arch;

        if (selected.IsNpu)
        {
            devType = GpuDeviceType.DirectMlNpu;
            arch = lower.Contains("hexagon", StringComparison.Ordinal)
                ? "Qualcomm Hexagon NPU (DirectML)"
                : lower.Contains("ai boost", StringComparison.Ordinal)
                    ? "Intel AI Boost NPU (DirectML)"
                    : (lower.Contains("xdna", StringComparison.Ordinal) || lower.Contains("ryzen ai", StringComparison.Ordinal))
                        ? "AMD XDNA Ryzen AI NPU (DirectML)"
                        : "DirectML NPU Accelerator";
        }
        else if (selected.IsIntel)
        {
            devType = selected.IsIntegrated ? GpuDeviceType.IntelIntegrated : GpuDeviceType.IntelDiscrete;
            if (lower.Contains("b580", StringComparison.Ordinal) || lower.Contains("b570", StringComparison.Ordinal))
                arch = "Intel Xe2-HPG (Battlemage)";
            else if (lower.Contains("a770", StringComparison.Ordinal) || lower.Contains("a750", StringComparison.Ordinal) || lower.Contains("a580", StringComparison.Ordinal) || lower.Contains("a380", StringComparison.Ordinal) || lower.Contains("arc", StringComparison.Ordinal))
                arch = "Intel Xe-HPG (Alchemist)";
            else
                arch = "Intel Xe (Iris Xe / UHD)";
        }
        else if (selected.IsAmd)
        {
            devType = selected.IsIntegrated ? GpuDeviceType.AmdIntegratedApu : GpuDeviceType.AmdDiscrete;
            arch = AmdRdnaEngine.ResolveArchitecture(desc, selected.IsIntegrated);
        }
        else if (selected.IsNvidia)
        {
            devType = GpuDeviceType.NvidiaDiscrete;
            arch = "NVIDIA DirectX 12 / DirectML Compute";
        }
        else
        {
            devType = GpuDeviceType.DirectMlGeneric;
            arch = "DirectML Generic";
        }

        long totalMem = (long)(selected.DedicatedVramBytes > 0 ? selected.DedicatedVramBytes : selected.SharedSystemMemoryBytes);

        _deviceInfo = new GpuDeviceInfo(
            DeviceName: desc,
            DeviceType: devType,
            Architecture: arch,
            ComputeUnitsOrSms: 0,
            TotalMemoryBytes: totalMem,
            IsUnifiedMemory: selected.IsIntegrated,
            SupportsPersistentRingBuffer: false,
            SupportsIntegerDotProduct: selected.IsNpu
        );

        _initialized = true;
    }

    public DirectMlGraphDelegate CreateGraphDelegate(bool allowSoftwareFallback = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_graphDelegate != null && allowSoftwareFallback)
            return _graphDelegate;

        return new DirectMlGraphDelegate(_preference, _targetAdapterIndex, allowSoftwareFallback);
    }

    public CompiledDirectMlGraph CompileGraph(DirectMlGraphDefinition graph)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_initialized)
            Initialize();

        return (_graphDelegate ?? CreateGraphDelegate(allowSoftwareFallback: _allowSoftwareFallback)).Compile(graph);
    }

    public void Synchronize()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _initialized = false;
        _graphDelegate?.Dispose();
        _graphDelegate = null;
    }
}
