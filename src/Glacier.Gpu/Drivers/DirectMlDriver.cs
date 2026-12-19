// <copyright file="DirectMlDriver.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;

namespace Glacier.Gpu.Drivers;

/// <summary>
/// Adapter selection policy for <see cref="DirectMlDriver"/> and <see cref="Engines.DirectMlEngine"/>.
/// </summary>
public enum DirectMlAdapterPreference
{
    /// <summary>Prefer hardware NPU first, then Intel/AMD/NVIDIA GPU adapters.</summary>
    AutoNpuFirst = 0,
    /// <summary>Select only dedicated NPU / Neural Processing adapters.</summary>
    NpuOnly = 1,
    /// <summary>Prefer discrete/integrated GPU adapters over NPUs.</summary>
    GpuOnly = 2,
    /// <summary>Use an explicit DXGI adapter index.</summary>
    ExplicitIndex = 3
}

/// <summary>
/// Direct hardware adapter discovery for Microsoft DirectML (DirectML.dll) and DirectX 12 (d3d12.dll).
/// Native Windows GPU &amp; NPU compute probe for Qualcomm Hexagon NPU, Intel AI Boost / Arc / Xe, AMD XDNA / Radeon, and NVIDIA GPUs.
/// Uses Native AOT-safe DXGI enumeration without reflection or RCWs.
/// </summary>
public static class DirectMlDriver
{
    private const string DirectMlLib = "DirectML.dll";
    private const string D3D12Lib = "d3d12.dll";
    private const string DxgiLib = "dxgi.dll";

    private static readonly Lazy<bool> _isAvailable = new(() =>
    {
        if (!OperatingSystem.IsWindows()) return false;
        try
        {
            var asm = typeof(DirectMlDriver).Assembly;
            bool dmlOk = (NativeLibrary.TryLoad(DirectMlLib, asm, DllImportSearchPath.System32, out IntPtr hDml) ||
                          NativeLibrary.TryLoad(DirectMlLib, asm, DllImportSearchPath.ApplicationDirectory, out hDml)) && hDml != IntPtr.Zero;
            bool d3dOk = NativeLibrary.TryLoad(D3D12Lib, asm, DllImportSearchPath.System32, out IntPtr hD3d) && hD3d != IntPtr.Zero;
            bool dxgiOk = NativeLibrary.TryLoad(DxgiLib, asm, DllImportSearchPath.System32, out IntPtr hDxgi) && hDxgi != IntPtr.Zero;
            return dmlOk && d3dOk && dxgiOk;
        }
        catch
        {
            return false;
        }
    });

    private static readonly Lazy<bool> _supportsCreateDevice1 = new(() =>
    {
        if (!OperatingSystem.IsWindows()) return false;
        try
        {
            var asm = typeof(DirectMlDriver).Assembly;
            if (!(NativeLibrary.TryLoad(DirectMlLib, asm, DllImportSearchPath.System32, out IntPtr hDml) ||
                  NativeLibrary.TryLoad(DirectMlLib, asm, DllImportSearchPath.ApplicationDirectory, out hDml)) || hDml == IntPtr.Zero)
                return false;
            return NativeLibrary.TryGetExport(hDml, "DMLCreateDevice1", out _);
        }
        catch
        {
            return false;
        }
    });

    public static bool IsAvailable() => _isAvailable.Value;

    /// <summary>Gets whether <c>DirectML.dll</c> exports <c>DMLCreateDevice1</c> (DirectML 1.2+ graph support).</summary>
    public static bool SupportsDirectMlGraphApi => _supportsCreateDevice1.Value;

    public sealed record DxgiAdapterInfo
    {
        public int Index { get; init; }
        public string Description { get; init; } = "";
        public uint VendorId { get; init; }
        public ulong DedicatedVramBytes { get; init; }
        public ulong SharedSystemMemoryBytes { get; init; }
        public bool IsIntegrated { get; init; }
        public bool IsNpu { get; init; }
        public bool IsIntel => VendorId == 0x8086;
        public bool IsAmd => VendorId == 0x1002;
        public bool IsNvidia => VendorId == 0x10DE;
        public bool IsQualcomm => VendorId == 0x5143 || VendorId == 0x4D4F4351;
    }

    private static readonly Lazy<List<DxgiAdapterInfo>> _adapters = new(EnumerateAdapters);

    public static IReadOnlyList<DxgiAdapterInfo> GetAdapters() => _adapters.Value;

    public static bool HasHardwareAdapter => GetAdapters().Count > 0;

    public static bool HasNpu
    {
        get
        {
            foreach (var a in GetAdapters())
                if (a.IsNpu) return true;
            return false;
        }
    }

    public static bool HasIntelGpu
    {
        get
        {
            foreach (var a in GetAdapters())
                if (a.IsIntel && !a.IsNpu) return true;
            return false;
        }
    }

    public static bool HasAmdGpu
    {
        get
        {
            foreach (var a in GetAdapters())
                if (a.IsAmd && !a.IsNpu) return true;
            return false;
        }
    }

    public static bool HasNvidiaGpu
    {
        get
        {
            foreach (var a in GetAdapters())
                if (a.IsNvidia) return true;
            return false;
        }
    }

    public static DxgiAdapterInfo? GetFirstAdapterForVendor(uint vendorId)
    {
        foreach (var a in GetAdapters())
            if (a.VendorId == vendorId) return a;
        return null;
    }

    /// <summary>
    /// Classifies whether an adapter description identifies an NPU / Neural Processing accelerator.
    /// </summary>
    public static bool IsNpuDescription(string? description)
    {
        if (string.IsNullOrWhiteSpace(description))
            return false;

        string lower = description.ToLowerInvariant();
        return lower.Contains("npu", StringComparison.Ordinal) ||
               lower.Contains("ai boost", StringComparison.Ordinal) ||
               lower.Contains("neural", StringComparison.Ordinal) ||
               lower.Contains("hexagon", StringComparison.Ordinal) ||
               lower.Contains("xdna", StringComparison.Ordinal) ||
               lower.Contains("ryzen ai", StringComparison.Ordinal) ||
               lower.Contains("ipu", StringComparison.Ordinal);
    }

    /// <summary>
    /// Selects the optimal adapter from <paramref name="adapters"/> according to <paramref name="preference"/>.
    /// </summary>
    public static DxgiAdapterInfo? SelectAdapter(
        IReadOnlyList<DxgiAdapterInfo> adapters,
        DirectMlAdapterPreference preference = DirectMlAdapterPreference.AutoNpuFirst,
        int explicitIndex = -1)
    {
        ArgumentNullException.ThrowIfNull(adapters);
        if (adapters.Count == 0)
            return null;

        if (explicitIndex >= 0)
        {
            for (int i = 0; i < adapters.Count; i++)
            {
                if (adapters[i].Index == explicitIndex)
                    return adapters[i];
            }
            if (explicitIndex < adapters.Count)
                return adapters[explicitIndex];
            return null;
        }

        if (preference == DirectMlAdapterPreference.ExplicitIndex)
            return null;

        if (preference == DirectMlAdapterPreference.NpuOnly)
        {
            for (int i = 0; i < adapters.Count; i++)
            {
                if (adapters[i].IsNpu)
                    return adapters[i];
            }
            return null;
        }

        if (preference == DirectMlAdapterPreference.AutoNpuFirst)
        {
            for (int i = 0; i < adapters.Count; i++)
            {
                if (adapters[i].IsNpu)
                    return adapters[i];
            }
        }

        for (int i = 0; i < adapters.Count; i++)
        {
            if (!adapters[i].IsNpu && (adapters[i].IsIntel || adapters[i].IsAmd))
                return adapters[i];
        }

        for (int i = 0; i < adapters.Count; i++)
        {
            if (!adapters[i].IsNpu)
                return adapters[i];
        }

        return adapters[0];
    }

    private static List<DxgiAdapterInfo> EnumerateAdapters()
    {
        if (!OperatingSystem.IsWindows())
            return new List<DxgiAdapterInfo>();

        return EnumerateAdaptersWindows();
    }

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static List<DxgiAdapterInfo> EnumerateAdaptersWindows()
    {
        var list = new List<DxgiAdapterInfo>();
        try
        {
            using var factory = Vortice.DXGI.DXGI.CreateDXGIFactory1<Vortice.DXGI.IDXGIFactory1>();
            for (uint index = 0; factory.EnumAdapters1(index, out Vortice.DXGI.IDXGIAdapter1 adapter).Success; index++)
            {
                using (adapter)
                {
                    var desc = adapter.Description1;
                    if ((desc.Flags & Vortice.DXGI.AdapterFlags.Software) != 0)
                        continue;

                    string descStr = desc.Description?.Trim() ?? string.Empty;
                    string lower = descStr.ToLowerInvariant();
                    ulong dedicatedVram = (ulong)desc.DedicatedVideoMemory;
                    ulong sharedMem = (ulong)desc.SharedSystemMemory;
                    bool isNpu = IsNpuDescription(descStr);
                    bool isIntegrated = isNpu ||
                                        lower.Contains("graphics", StringComparison.Ordinal) ||
                                        lower.Contains("890m", StringComparison.Ordinal) ||
                                        lower.Contains("780m", StringComparison.Ordinal) ||
                                        lower.Contains("680m", StringComparison.Ordinal) ||
                                        lower.Contains("iris", StringComparison.Ordinal) ||
                                        lower.Contains("uhd", StringComparison.Ordinal) ||
                                        (dedicatedVram == 0 && sharedMem > 0);

                    list.Add(new DxgiAdapterInfo
                    {
                        Index = (int)index,
                        Description = descStr,
                        VendorId = (uint)desc.VendorId,
                        DedicatedVramBytes = dedicatedVram,
                        SharedSystemMemoryBytes = sharedMem,
                        IsIntegrated = isIntegrated,
                        IsNpu = isNpu
                    });
                }
            }
        }
        catch
        {
            // Headless or unsupported DXGI environment
        }

        return list;
    }
}
