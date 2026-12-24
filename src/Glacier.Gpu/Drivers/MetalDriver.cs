// <copyright file="MetalDriver.cs" company="Glacier High-Performance Ecosystem">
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
/// Pure C# Native AOT <see cref="LibraryImportAttribute"/> bindings for the Apple Objective-C runtime
/// (<c>/usr/lib/libobjc.A.dylib</c>) and Apple Metal framework (<c>/System/Library/Frameworks/Metal.framework/Metal</c>).
/// <para>
/// ABI Safety:
/// <list type="bullet">
/// <item><description>On Apple ARM64 (Apple Silicon), <c>objc_msgSend</c> MUST be invoked via non-variadic typed trampolines matching the exact fixed parameter types (variadic args use the stack on AAPCS64 whereas fixed args use registers).</description></item>
/// <item><description>Objective-C <c>BOOL</c> is 1 byte (<c>signed char</c> / <c>_Bool</c>); all boolean trampolines marshal <see cref="byte"/> rather than 4-byte Win32 <c>BOOL</c>.</description></item>
/// <item><description>On macOS x64, structs larger than 16 bytes returned by value would require <c>objc_msgSend_stret</c> (not needed for void/pointer/scalar queries, and absent on arm64). Structs passed by value (<see cref="MTLSize"/>, 24 bytes) use standard <c>objc_msgSend</c> on both arm64 and x64.</description></item>
/// <item><description>Every native entry point is strictly runtime-guarded by <c>OperatingSystem.IsMacOS() || OperatingSystem.IsIOS()</c> and isolated behind <see cref="MethodImplOptions.NoInlining"/> boundaries so loading on Windows/Linux never touches Apple dylibs.</description></item>
/// </list>
/// </para>
/// </summary>
public static unsafe partial class MetalDriver
{
    private const string LibObjc = "/usr/lib/libobjc.A.dylib";
    private const string MetalFramework = "/System/Library/Frameworks/Metal.framework/Metal";

    // =========================================================================
    // Objective-C Runtime P/Invokes (/usr/lib/libobjc.A.dylib)
    // =========================================================================

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_getClass", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr ObjcGetClassNative(string className);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "sel_registerName", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr SelRegisterNameNative(string selectorName);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_retain")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr ObjcRetainNative(IntPtr obj);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_release")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial void ObjcReleaseNative(IntPtr obj);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_autoreleasePoolPush")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr AutoreleasePoolPushNative();

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_autoreleasePoolPop")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial void AutoreleasePoolPopNative(IntPtr pool);

    // =========================================================================
    // Typed non-variadic objc_msgSend Trampolines (ARM64 + x64 ABI-safe)
    // =========================================================================

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial void MsgSend_Void(IntPtr receiver, IntPtr selector);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial void MsgSend_Void_IntPtr(IntPtr receiver, IntPtr selector, IntPtr arg1);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial void MsgSend_Void_IntPtr_NUInt_NUInt(IntPtr receiver, IntPtr selector, IntPtr arg1, nuint arg2, nuint arg3);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial void MsgSend_Void_MTLSize_MTLSize(IntPtr receiver, IntPtr selector, MTLSize arg1, MTLSize arg2);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr MsgSend_IntPtr(IntPtr receiver, IntPtr selector);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr MsgSend_IntPtr_IntPtr(IntPtr receiver, IntPtr selector, IntPtr arg1);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr MsgSend_IntPtr_NUInt(IntPtr receiver, IntPtr selector, nuint arg1);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr MsgSend_IntPtr_NUInt_NUInt(IntPtr receiver, IntPtr selector, nuint arg1, nuint arg2);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr MsgSend_IntPtr_IntPtr_NUInt_NUInt(IntPtr receiver, IntPtr selector, IntPtr arg1, nuint arg2, nuint arg3);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr MsgSend_IntPtr_IntPtr_RefIntPtr(IntPtr receiver, IntPtr selector, IntPtr arg1, ref IntPtr arg2);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr MsgSend_IntPtr_IntPtr_IntPtr_RefIntPtr(IntPtr receiver, IntPtr selector, IntPtr arg1, IntPtr arg2, ref IntPtr arg3);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial nuint MsgSend_NUInt(IntPtr receiver, IntPtr selector);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial ulong MsgSend_UInt64(IntPtr receiver, IntPtr selector);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial byte MsgSend_Byte(IntPtr receiver, IntPtr selector);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial byte MsgSend_Byte_NInt(IntPtr receiver, IntPtr selector, nint arg1);

    // =========================================================================
    // Metal Framework P/Invokes (/System/Library/Frameworks/Metal.framework/Metal)
    // =========================================================================

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(MetalFramework, EntryPoint = "MTLCreateSystemDefaultDevice")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr MTLCreateSystemDefaultDeviceNative();

    // Note: MTLCopyAllDevices is macOS-only (iOS exposes only MTLCreateSystemDefaultDevice).
    [SupportedOSPlatform("macos")]
    [LibraryImport(MetalFramework, EntryPoint = "MTLCopyAllDevices")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr MTLCopyAllDevicesNative();

    // =========================================================================
    // Cached Objective-C Selectors & Classes (macOS/iOS only; lazy via NoInlining)
    // =========================================================================

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    private static class AppleSelectors
    {
        public static readonly IntPtr Count = SelRegisterNameNative("count");
        public static readonly IntPtr ObjectAtIndex = SelRegisterNameNative("objectAtIndex:");
        public static readonly IntPtr Name = SelRegisterNameNative("name");
        public static readonly IntPtr HasUnifiedMemory = SelRegisterNameNative("hasUnifiedMemory");
        public static readonly IntPtr IsLowPower = SelRegisterNameNative("isLowPower");
        public static readonly IntPtr IsHeadless = SelRegisterNameNative("isHeadless");
        public static readonly IntPtr RecommendedMaxWorkingSetSize = SelRegisterNameNative("recommendedMaxWorkingSetSize");
        public static readonly IntPtr SupportsFamily = SelRegisterNameNative("supportsFamily:");
        public static readonly IntPtr NewCommandQueue = SelRegisterNameNative("newCommandQueue");
        public static readonly IntPtr NewBufferWithLengthOptions = SelRegisterNameNative("newBufferWithLength:options:");
        public static readonly IntPtr NewBufferWithBytesLengthOptions = SelRegisterNameNative("newBufferWithBytes:length:options:");
        public static readonly IntPtr Contents = SelRegisterNameNative("contents");
        public static readonly IntPtr Length = SelRegisterNameNative("length");
        public static readonly IntPtr NewLibraryWithSourceOptionsError = SelRegisterNameNative("newLibraryWithSource:options:error:");
        public static readonly IntPtr LocalizedDescription = SelRegisterNameNative("localizedDescription");
        public static readonly IntPtr NewFunctionWithName = SelRegisterNameNative("newFunctionWithName:");
        public static readonly IntPtr NewComputePipelineStateWithFunctionError = SelRegisterNameNative("newComputePipelineStateWithFunction:error:");
        public static readonly IntPtr MaxTotalThreadsPerThreadgroup = SelRegisterNameNative("maxTotalThreadsPerThreadgroup");
        public static readonly IntPtr ThreadExecutionWidth = SelRegisterNameNative("threadExecutionWidth");
        public static readonly IntPtr CommandBuffer = SelRegisterNameNative("commandBuffer");
        public static readonly IntPtr ComputeCommandEncoder = SelRegisterNameNative("computeCommandEncoder");
        public static readonly IntPtr SetComputePipelineState = SelRegisterNameNative("setComputePipelineState:");
        public static readonly IntPtr SetBufferOffsetAtIndex = SelRegisterNameNative("setBuffer:offset:atIndex:");
        public static readonly IntPtr SetBytesLengthAtIndex = SelRegisterNameNative("setBytes:length:atIndex:");
        public static readonly IntPtr DispatchThreadgroupsThreadsPerThreadgroup = SelRegisterNameNative("dispatchThreadgroups:threadsPerThreadgroup:");
        public static readonly IntPtr DispatchThreadsThreadsPerThreadgroup = SelRegisterNameNative("dispatchThreads:threadsPerThreadgroup:");
        public static readonly IntPtr EndEncoding = SelRegisterNameNative("endEncoding");
        public static readonly IntPtr Commit = SelRegisterNameNative("commit");
        public static readonly IntPtr WaitUntilCompleted = SelRegisterNameNative("waitUntilCompleted");
        public static readonly IntPtr StringWithUtf8String = SelRegisterNameNative("stringWithUTF8String:");
        public static readonly IntPtr Utf8String = SelRegisterNameNative("UTF8String");
        public static readonly IntPtr NsStringClass = ObjcGetClassNative("NSString");
    }

    // =========================================================================
    // Availability & Safe Guarded Entry Points
    // =========================================================================

    private static readonly Lazy<bool> _isAvailable = new(ProbeAvailability);

    /// <summary>Gets whether the Apple Metal framework and Objective-C runtime are available on this host.</summary>
    public static bool IsAvailable() => _isAvailable.Value;

    /// <summary>Gets the shared native <see cref="IMetalRuntime"/> implementation.</summary>
    public static IMetalRuntime NativeRuntime { get; } = new NativeMetalRuntime();

    private static bool ProbeAvailability()
    {
        if (!OperatingSystem.IsMacOS() && !OperatingSystem.IsIOS())
            return false;

        return ProbeAvailabilityApple();
    }

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool ProbeAvailabilityApple()
    {
        try
        {
            if (!NativeLibrary.TryLoad(LibObjc, out IntPtr hObjc) || hObjc == IntPtr.Zero)
                return false;
            if (!NativeLibrary.TryLoad(MetalFramework, out IntPtr hMetal) || hMetal == IntPtr.Zero)
                return false;

            IntPtr device = MTLCreateSystemDefaultDeviceNative();
            if (device == IntPtr.Zero)
                return false;

            ObjcReleaseNative(device);
            return true;
        }
        catch
        {
            return false;
        }
    }

    public static int GetDeviceCount()
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            return GetDeviceCountApple();
        return 0;
    }

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static int GetDeviceCountApple()
    {
        if (!IsAvailable())
            return 0;

        if (OperatingSystem.IsMacOS())
        {
            IntPtr pool = AutoreleasePoolPushNative();
            IntPtr devices = IntPtr.Zero;
            try
            {
                devices = MTLCopyAllDevicesNative();
                if (devices != IntPtr.Zero)
                {
                    return (int)MsgSend_NUInt(devices, AppleSelectors.Count);
                }
            }
            finally
            {
                if (devices != IntPtr.Zero)
                    ObjcReleaseNative(devices);
                AutoreleasePoolPopNative(pool);
            }
        }

        IntPtr defDev = MTLCreateSystemDefaultDeviceNative();
        if (defDev == IntPtr.Zero)
            return 0;
        ObjcReleaseNative(defDev);
        return 1;
    }

    public static IntPtr CreateDevice(int deviceIndex = 0)
    {
        if (deviceIndex < 0)
            throw new ArgumentOutOfRangeException(nameof(deviceIndex), "Device index must be non-negative.");

        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            return CreateDeviceApple(deviceIndex);

        throw new PlatformNotSupportedException("Apple Metal is only supported on macOS and iOS.");
    }

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static IntPtr CreateDeviceApple(int deviceIndex)
    {
        if (OperatingSystem.IsMacOS())
        {
            IntPtr pool = AutoreleasePoolPushNative();
            IntPtr devices = IntPtr.Zero;
            try
            {
                devices = MTLCopyAllDevicesNative();
                if (devices != IntPtr.Zero)
                {
                    nuint count = MsgSend_NUInt(devices, AppleSelectors.Count);
                    if ((nuint)deviceIndex >= count)
                        throw new ArgumentOutOfRangeException(nameof(deviceIndex), $"Metal device index {deviceIndex} out of range (count={count}).");

                    IntPtr borrowed = MsgSend_IntPtr_NUInt(devices, AppleSelectors.ObjectAtIndex, (nuint)deviceIndex);
                    if (borrowed != IntPtr.Zero)
                    {
                        return ObjcRetainNative(borrowed);
                    }
                }
            }
            finally
            {
                if (devices != IntPtr.Zero)
                    ObjcReleaseNative(devices);
                AutoreleasePoolPopNative(pool);
            }
        }

        if (deviceIndex != 0)
            throw new ArgumentOutOfRangeException(nameof(deviceIndex), "Only device index 0 is supported via MTLCreateSystemDefaultDevice.");

        IntPtr dev = MTLCreateSystemDefaultDeviceNative();
        if (dev == IntPtr.Zero)
            throw new PlatformNotSupportedException("MTLCreateSystemDefaultDevice returned null.");
        return dev;
    }

    // =========================================================================
    // Apple Silicon Family Detection (M1 - M6 & A18)
    // =========================================================================

    /// <summary>
    /// Resolves Apple Silicon GPU generation, Metal GPU family, core count estimates, and hardware features
    /// across M1, M2, M3, M4, M5, M6, and A18/A18 Pro devices.
    /// </summary>
    public static AppleSiliconFamilyInfo ResolveAppleGpuFamily(string? deviceName, Func<MTLGPUFamily, bool>? supportsFamily = null)
    {
        string name = deviceName?.Trim() ?? string.Empty;
        string lower = name.ToLowerInvariant();

        bool Probe(MTLGPUFamily fam) => supportsFamily != null && supportsFamily(fam);

        MTLGPUFamily highest = MTLGPUFamily.Unknown;
        if (Probe(MTLGPUFamily.Apple11)) highest = MTLGPUFamily.Apple11;
        else if (Probe(MTLGPUFamily.Apple10)) highest = MTLGPUFamily.Apple10;
        else if (Probe(MTLGPUFamily.Apple9)) highest = MTLGPUFamily.Apple9;
        else if (Probe(MTLGPUFamily.Apple8)) highest = MTLGPUFamily.Apple8;
        else if (Probe(MTLGPUFamily.Apple7)) highest = MTLGPUFamily.Apple7;
        else if (Probe(MTLGPUFamily.Apple6)) highest = MTLGPUFamily.Apple6;

        if (lower.Contains("m6", StringComparison.Ordinal))
        {
            var fam = highest >= MTLGPUFamily.Apple11 ? highest : MTLGPUFamily.Apple11;
            int cores = lower.Contains("ultra") ? 80 : lower.Contains("max") ? 40 : lower.Contains("pro") ? 20 : 12;
            return new AppleSiliconFamilyInfo("Apple M6", $"Apple Silicon M6 ({fam})", fam, cores, true, true, true, true);
        }

        if (lower.Contains("m5", StringComparison.Ordinal))
        {
            var fam = highest >= MTLGPUFamily.Apple10 ? highest : MTLGPUFamily.Apple10;
            int cores = lower.Contains("ultra") ? 80 : lower.Contains("max") ? 40 : lower.Contains("pro") ? 20 : 10;
            return new AppleSiliconFamilyInfo("Apple M5", $"Apple Silicon M5 ({fam})", fam, cores, true, true, true, true);
        }

        if (lower.Contains("m4", StringComparison.Ordinal))
        {
            var fam = highest >= MTLGPUFamily.Apple9 ? highest : MTLGPUFamily.Apple9;
            int cores = lower.Contains("ultra") ? 80 : lower.Contains("max") ? 40 : lower.Contains("pro") ? 20 : 10;
            return new AppleSiliconFamilyInfo("Apple M4", $"Apple Silicon M4 ({fam})", fam, cores, true, true, true, true);
        }

        if (lower.Contains("m3", StringComparison.Ordinal))
        {
            var fam = highest >= MTLGPUFamily.Apple9 ? highest : MTLGPUFamily.Apple9;
            int cores = lower.Contains("ultra") ? 80 : lower.Contains("max") ? 40 : lower.Contains("pro") ? 18 : 10;
            return new AppleSiliconFamilyInfo("Apple M3", $"Apple Silicon M3 ({fam})", fam, cores, true, true, true, true);
        }

        if (lower.Contains("a18", StringComparison.Ordinal))
        {
            var fam = highest >= MTLGPUFamily.Apple9 ? highest : MTLGPUFamily.Apple9;
            int cores = lower.Contains("pro") ? 6 : 5;
            return new AppleSiliconFamilyInfo("Apple A18", $"Apple Silicon A18 ({fam})", fam, cores, true, true, true, true);
        }

        if (lower.Contains("m2", StringComparison.Ordinal))
        {
            var fam = highest >= MTLGPUFamily.Apple8 ? highest : MTLGPUFamily.Apple8;
            int cores = lower.Contains("ultra") ? 76 : lower.Contains("max") ? 38 : lower.Contains("pro") ? 19 : 10;
            return new AppleSiliconFamilyInfo("Apple M2", $"Apple Silicon M2 ({fam})", fam, cores, true, false, false, false);
        }

        if (lower.Contains("m1", StringComparison.Ordinal))
        {
            var fam = highest >= MTLGPUFamily.Apple7 ? highest : MTLGPUFamily.Apple7;
            int cores = lower.Contains("ultra") ? 64 : lower.Contains("max") ? 32 : lower.Contains("pro") ? 16 : 8;
            return new AppleSiliconFamilyInfo("Apple M1", $"Apple Silicon M1 ({fam})", fam, cores, false, false, false, false);
        }

        return highest switch
        {
            MTLGPUFamily.Apple11 => new AppleSiliconFamilyInfo("Apple Silicon Gen11", "Apple Silicon (Apple11)", highest, 12, true, true, true, true),
            MTLGPUFamily.Apple10 => new AppleSiliconFamilyInfo("Apple Silicon Gen10", "Apple Silicon (Apple10)", highest, 16, true, true, true, true),
            MTLGPUFamily.Apple9 => new AppleSiliconFamilyInfo("Apple Silicon Gen9", "Apple Silicon (Apple9)", highest, 10, true, true, true, true),
            MTLGPUFamily.Apple8 => new AppleSiliconFamilyInfo("Apple Silicon Gen8", "Apple Silicon (Apple8)", highest, 10, true, false, false, false),
            MTLGPUFamily.Apple7 => new AppleSiliconFamilyInfo("Apple Silicon Gen7", "Apple Silicon (Apple7)", highest, 8, false, false, false, false),
            _ => new AppleSiliconFamilyInfo("Apple Metal", $"Apple Metal ({(highest == MTLGPUFamily.Unknown ? "Common" : highest.ToString())})", highest, 8, false, false, false, false)
        };
    }

    // =========================================================================
    // Native IMetalRuntime Implementation
    // =========================================================================

    internal sealed class NativeMetalRuntime : IMetalRuntime
    {
        public bool IsAvailable => MetalDriver.IsAvailable();

        public int GetDeviceCount() => MetalDriver.GetDeviceCount();

        public IntPtr CreateDevice(int deviceIndex = 0) => MetalDriver.CreateDevice(deviceIndex);

        public void RetainObject(IntPtr handle)
        {
            if (handle == IntPtr.Zero) return;
            if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            {
                RetainApple(handle);
                return;
            }
            throw new PlatformNotSupportedException("Apple Metal runtime is only supported on macOS and iOS.");
        }

        public void ReleaseObject(IntPtr handle)
        {
            if (handle == IntPtr.Zero) return;
            if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            {
                ReleaseApple(handle);
                return;
            }
            throw new PlatformNotSupportedException("Apple Metal runtime is only supported on macOS and iOS.");
        }

        public MetalDeviceProperties GetDeviceProperties(IntPtr device)
        {
            EnsureValidHandle(device, nameof(device));
            if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
                return GetDevicePropertiesApple(device);
            throw new PlatformNotSupportedException("Apple Metal runtime is only supported on macOS and iOS.");
        }

        public bool SupportsFamily(IntPtr device, MTLGPUFamily family)
        {
            EnsureValidHandle(device, nameof(device));
            if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
                return SupportsFamilyApple(device, family);
            throw new PlatformNotSupportedException("Apple Metal runtime is only supported on macOS and iOS.");
        }

        public IntPtr CreateCommandQueue(IntPtr device)
        {
            EnsureValidHandle(device, nameof(device));
            if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
                return CreateCommandQueueApple(device);
            throw new PlatformNotSupportedException("Apple Metal runtime is only supported on macOS and iOS.");
        }

        public IntPtr CreateSharedBuffer(IntPtr device, nuint byteLength)
        {
            EnsureValidHandle(device, nameof(device));
            if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
                return CreateSharedBufferApple(device, byteLength);
            throw new PlatformNotSupportedException("Apple Metal runtime is only supported on macOS and iOS.");
        }

        public IntPtr CreateSharedBufferWithBytes(IntPtr device, ReadOnlySpan<byte> data)
        {
            EnsureValidHandle(device, nameof(device));
            if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
                return CreateSharedBufferWithBytesApple(device, data);
            throw new PlatformNotSupportedException("Apple Metal runtime is only supported on macOS and iOS.");
        }

        public IntPtr GetBufferContents(IntPtr buffer)
        {
            EnsureValidHandle(buffer, nameof(buffer));
            if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
                return GetBufferContentsApple(buffer);
            throw new PlatformNotSupportedException("Apple Metal runtime is only supported on macOS and iOS.");
        }

        public nuint GetBufferLength(IntPtr buffer)
        {
            EnsureValidHandle(buffer, nameof(buffer));
            if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
                return GetBufferLengthApple(buffer);
            throw new PlatformNotSupportedException("Apple Metal runtime is only supported on macOS and iOS.");
        }

        public IntPtr CompileLibrary(IntPtr device, string mslSource, out string? errorMessage)
        {
            EnsureValidHandle(device, nameof(device));
            ArgumentException.ThrowIfNullOrWhiteSpace(mslSource);
            if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
                return CompileLibraryApple(device, mslSource, out errorMessage);
            throw new PlatformNotSupportedException("Apple Metal runtime is only supported on macOS and iOS.");
        }

        public IntPtr GetFunction(IntPtr library, string functionName)
        {
            EnsureValidHandle(library, nameof(library));
            ArgumentException.ThrowIfNullOrWhiteSpace(functionName);
            if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
                return GetFunctionApple(library, functionName);
            throw new PlatformNotSupportedException("Apple Metal runtime is only supported on macOS and iOS.");
        }

        public IntPtr CreateComputePipelineState(IntPtr device, IntPtr function, out string? errorMessage)
        {
            EnsureValidHandle(device, nameof(device));
            EnsureValidHandle(function, nameof(function));
            if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
                return CreateComputePipelineStateApple(device, function, out errorMessage);
            throw new PlatformNotSupportedException("Apple Metal runtime is only supported on macOS and iOS.");
        }

        public nuint GetMaxTotalThreadsPerThreadgroup(IntPtr pipelineState)
        {
            EnsureValidHandle(pipelineState, nameof(pipelineState));
            if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
                return GetMaxTotalThreadsPerThreadgroupApple(pipelineState);
            throw new PlatformNotSupportedException("Apple Metal runtime is only supported on macOS and iOS.");
        }

        public nuint GetThreadExecutionWidth(IntPtr pipelineState)
        {
            EnsureValidHandle(pipelineState, nameof(pipelineState));
            if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
                return GetThreadExecutionWidthApple(pipelineState);
            throw new PlatformNotSupportedException("Apple Metal runtime is only supported on macOS and iOS.");
        }

        public IntPtr CreateCommandBuffer(IntPtr commandQueue)
        {
            EnsureValidHandle(commandQueue, nameof(commandQueue));
            if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
                return CreateCommandBufferApple(commandQueue);
            throw new PlatformNotSupportedException("Apple Metal runtime is only supported on macOS and iOS.");
        }

        public IntPtr CreateComputeCommandEncoder(IntPtr commandBuffer)
        {
            EnsureValidHandle(commandBuffer, nameof(commandBuffer));
            if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
                return CreateComputeCommandEncoderApple(commandBuffer);
            throw new PlatformNotSupportedException("Apple Metal runtime is only supported on macOS and iOS.");
        }

        public void SetComputePipelineState(IntPtr encoder, IntPtr pipelineState)
        {
            EnsureValidHandle(encoder, nameof(encoder));
            EnsureValidHandle(pipelineState, nameof(pipelineState));
            if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            {
                SetComputePipelineStateApple(encoder, pipelineState);
                return;
            }
            throw new PlatformNotSupportedException("Apple Metal runtime is only supported on macOS and iOS.");
        }

        public void SetBuffer(IntPtr encoder, IntPtr buffer, nuint offset, nuint index)
        {
            EnsureValidHandle(encoder, nameof(encoder));
            EnsureValidHandle(buffer, nameof(buffer));
            if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            {
                SetBufferApple(encoder, buffer, offset, index);
                return;
            }
            throw new PlatformNotSupportedException("Apple Metal runtime is only supported on macOS and iOS.");
        }

        public void SetBytes(IntPtr encoder, ReadOnlySpan<byte> data, nuint index)
        {
            EnsureValidHandle(encoder, nameof(encoder));
            if (data.Length > 4096)
                throw new ArgumentOutOfRangeException(nameof(data), "Metal setBytes inline buffer cannot exceed 4096 bytes.");
            if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            {
                SetBytesApple(encoder, data, index);
                return;
            }
            throw new PlatformNotSupportedException("Apple Metal runtime is only supported on macOS and iOS.");
        }

        public void DispatchThreadgroups(IntPtr encoder, MTLSize threadgroupsPerGrid, MTLSize threadsPerThreadgroup)
        {
            EnsureValidHandle(encoder, nameof(encoder));
            if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            {
                DispatchThreadgroupsApple(encoder, threadgroupsPerGrid, threadsPerThreadgroup);
                return;
            }
            throw new PlatformNotSupportedException("Apple Metal runtime is only supported on macOS and iOS.");
        }

        public void DispatchThreads(IntPtr encoder, MTLSize threadsPerGrid, MTLSize threadsPerThreadgroup)
        {
            EnsureValidHandle(encoder, nameof(encoder));
            if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            {
                DispatchThreadsApple(encoder, threadsPerGrid, threadsPerThreadgroup);
                return;
            }
            throw new PlatformNotSupportedException("Apple Metal runtime is only supported on macOS and iOS.");
        }

        public void EndEncoding(IntPtr encoder)
        {
            EnsureValidHandle(encoder, nameof(encoder));
            if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            {
                EndEncodingApple(encoder);
                return;
            }
            throw new PlatformNotSupportedException("Apple Metal runtime is only supported on macOS and iOS.");
        }

        public void Commit(IntPtr commandBuffer)
        {
            EnsureValidHandle(commandBuffer, nameof(commandBuffer));
            if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            {
                CommitApple(commandBuffer);
                return;
            }
            throw new PlatformNotSupportedException("Apple Metal runtime is only supported on macOS and iOS.");
        }

        public void WaitUntilCompleted(IntPtr commandBuffer)
        {
            EnsureValidHandle(commandBuffer, nameof(commandBuffer));
            if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            {
                WaitUntilCompletedApple(commandBuffer);
                return;
            }
            throw new PlatformNotSupportedException("Apple Metal runtime is only supported on macOS and iOS.");
        }

        internal void DispatchThreadgroupsSync(
            IntPtr commandQueue,
            IntPtr pipelineState,
            MTLSize threadgroupsPerGrid,
            MTLSize threadsPerThreadgroup,
            ReadOnlySpan<Engines.MetalBufferBinding> buffers,
            ReadOnlySpan<byte> inlineBytes,
            nuint inlineIndex)
        {
            EnsureValidHandle(commandQueue, nameof(commandQueue));
            EnsureValidHandle(pipelineState, nameof(pipelineState));
            if (inlineBytes.Length > 4096)
                throw new ArgumentOutOfRangeException(nameof(inlineBytes), "Metal setBytes inline buffer cannot exceed 4096 bytes.");
            for (int i = 0; i < buffers.Length; i++)
                EnsureValidHandle(buffers[i].BufferHandle, nameof(buffers));

            if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            {
                DispatchThreadgroupsSyncApple(
                    commandQueue,
                    pipelineState,
                    threadgroupsPerGrid,
                    threadsPerThreadgroup,
                    buffers,
                    inlineBytes,
                    inlineIndex);
                return;
            }
            throw new PlatformNotSupportedException("Apple Metal runtime is only supported on macOS and iOS.");
        }

        [SupportedOSPlatform("macos")]
        [SupportedOSPlatform("ios")]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void DispatchThreadgroupsSyncApple(
            IntPtr commandQueue,
            IntPtr pipelineState,
            MTLSize threadgroupsPerGrid,
            MTLSize threadsPerThreadgroup,
            ReadOnlySpan<Engines.MetalBufferBinding> buffers,
            ReadOnlySpan<byte> inlineBytes,
            nuint inlineIndex)
        {
            IntPtr pool = AutoreleasePoolPushNative();
            IntPtr encoder = IntPtr.Zero;
            bool ended = false;
            try
            {
                IntPtr cmdBuffer = MsgSend_IntPtr(commandQueue, AppleSelectors.CommandBuffer);
                if (cmdBuffer == IntPtr.Zero)
                    throw new InvalidOperationException("Failed to create MTLCommandBuffer.");

                encoder = MsgSend_IntPtr(cmdBuffer, AppleSelectors.ComputeCommandEncoder);
                if (encoder == IntPtr.Zero)
                    throw new InvalidOperationException("Failed to create MTLComputeCommandEncoder.");

                MsgSend_Void_IntPtr(encoder, AppleSelectors.SetComputePipelineState, pipelineState);

                for (int i = 0; i < buffers.Length; i++)
                {
                    ref readonly var b = ref buffers[i];
                    MsgSend_Void_IntPtr_NUInt_NUInt(encoder, AppleSelectors.SetBufferOffsetAtIndex, b.BufferHandle, b.Offset, b.Index);
                }

                if (!inlineBytes.IsEmpty)
                {
                    fixed (byte* pData = inlineBytes)
                    {
                        MsgSend_Void_IntPtr_NUInt_NUInt(encoder, AppleSelectors.SetBytesLengthAtIndex, (IntPtr)pData, (nuint)inlineBytes.Length, inlineIndex);
                    }
                }

                MsgSend_Void_MTLSize_MTLSize(encoder, AppleSelectors.DispatchThreadgroupsThreadsPerThreadgroup, threadgroupsPerGrid, threadsPerThreadgroup);
                MsgSend_Void(encoder, AppleSelectors.EndEncoding);
                ended = true;

                MsgSend_Void(cmdBuffer, AppleSelectors.Commit);
                MsgSend_Void(cmdBuffer, AppleSelectors.WaitUntilCompleted);
            }
            finally
            {
                if (encoder != IntPtr.Zero && !ended)
                {
                    try { MsgSend_Void(encoder, AppleSelectors.EndEncoding); }
                    catch { /* Best-effort cleanup before popping pool */ }
                }
                AutoreleasePoolPopNative(pool);
            }
        }

        private static void EnsureValidHandle(IntPtr handle, string paramName)
        {
            if (handle == IntPtr.Zero)
                throw new ArgumentException("Metal native handle cannot be zero.", paramName);
        }

        [SupportedOSPlatform("macos")]
        [SupportedOSPlatform("ios")]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void RetainApple(IntPtr handle) => ObjcRetainNative(handle);

        [SupportedOSPlatform("macos")]
        [SupportedOSPlatform("ios")]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void ReleaseApple(IntPtr handle) => ObjcReleaseNative(handle);

        [SupportedOSPlatform("macos")]
        [SupportedOSPlatform("ios")]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static MetalDeviceProperties GetDevicePropertiesApple(IntPtr device)
        {
            IntPtr pool = AutoreleasePoolPushNative();
            try
            {
                IntPtr nsName = MsgSend_IntPtr(device, AppleSelectors.Name);
                string name = ReadNsString(nsName) ?? "Apple Metal GPU";

                bool unified = MsgSend_Byte(device, AppleSelectors.HasUnifiedMemory) != 0;
                bool lowPower = MsgSend_Byte(device, AppleSelectors.IsLowPower) != 0;
                bool headless = MsgSend_Byte(device, AppleSelectors.IsHeadless) != 0;
                ulong maxWorkingSet = MsgSend_UInt64(device, AppleSelectors.RecommendedMaxWorkingSetSize);

                MTLGPUFamily highest = MTLGPUFamily.Unknown;
                if (SupportsFamilyApple(device, MTLGPUFamily.Apple11)) highest = MTLGPUFamily.Apple11;
                else if (SupportsFamilyApple(device, MTLGPUFamily.Apple10)) highest = MTLGPUFamily.Apple10;
                else if (SupportsFamilyApple(device, MTLGPUFamily.Apple9)) highest = MTLGPUFamily.Apple9;
                else if (SupportsFamilyApple(device, MTLGPUFamily.Apple8)) highest = MTLGPUFamily.Apple8;
                else if (SupportsFamilyApple(device, MTLGPUFamily.Apple7)) highest = MTLGPUFamily.Apple7;
                else if (SupportsFamilyApple(device, MTLGPUFamily.Apple6)) highest = MTLGPUFamily.Apple6;
                else if (SupportsFamilyApple(device, MTLGPUFamily.Common3)) highest = MTLGPUFamily.Common3;

                return new MetalDeviceProperties(
                    Name: name,
                    HasUnifiedMemory: unified,
                    IsLowPower: lowPower,
                    IsHeadless: headless,
                    RecommendedMaxWorkingSetSize: maxWorkingSet,
                    MaxThreadsPerThreadgroupWidth: 1024,
                    HighestSupportedFamily: highest
                );
            }
            finally
            {
                AutoreleasePoolPopNative(pool);
            }
        }

        [SupportedOSPlatform("macos")]
        [SupportedOSPlatform("ios")]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static bool SupportsFamilyApple(IntPtr device, MTLGPUFamily family)
        {
            return MsgSend_Byte_NInt(device, AppleSelectors.SupportsFamily, (nint)family) != 0;
        }

        [SupportedOSPlatform("macos")]
        [SupportedOSPlatform("ios")]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static IntPtr CreateCommandQueueApple(IntPtr device)
        {
            IntPtr queue = MsgSend_IntPtr(device, AppleSelectors.NewCommandQueue);
            if (queue == IntPtr.Zero)
                throw new InvalidOperationException("Failed to create MTLCommandQueue.");
            return queue;
        }

        [SupportedOSPlatform("macos")]
        [SupportedOSPlatform("ios")]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static IntPtr CreateSharedBufferApple(IntPtr device, nuint byteLength)
        {
            nuint allocLen = byteLength < 16 ? 16 : byteLength;
            IntPtr buf = MsgSend_IntPtr_NUInt_NUInt(
                device,
                AppleSelectors.NewBufferWithLengthOptions,
                allocLen,
                (nuint)MTLResourceOptions.StorageModeShared);

            if (buf == IntPtr.Zero)
                throw new OutOfMemoryException($"Metal newBufferWithLength:{allocLen} failed.");
            return buf;
        }

        [SupportedOSPlatform("macos")]
        [SupportedOSPlatform("ios")]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static IntPtr CreateSharedBufferWithBytesApple(IntPtr device, ReadOnlySpan<byte> data)
        {
            if (data.IsEmpty)
                return CreateSharedBufferApple(device, 16);

            fixed (byte* pData = data)
            {
                IntPtr buf = MsgSend_IntPtr_IntPtr_NUInt_NUInt(
                    device,
                    AppleSelectors.NewBufferWithBytesLengthOptions,
                    (IntPtr)pData,
                    (nuint)data.Length,
                    (nuint)MTLResourceOptions.StorageModeShared);

                if (buf == IntPtr.Zero)
                    throw new OutOfMemoryException($"Metal newBufferWithBytes:{data.Length} failed.");
                return buf;
            }
        }

        [SupportedOSPlatform("macos")]
        [SupportedOSPlatform("ios")]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static IntPtr GetBufferContentsApple(IntPtr buffer)
        {
            return MsgSend_IntPtr(buffer, AppleSelectors.Contents);
        }

        [SupportedOSPlatform("macos")]
        [SupportedOSPlatform("ios")]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static nuint GetBufferLengthApple(IntPtr buffer)
        {
            return MsgSend_NUInt(buffer, AppleSelectors.Length);
        }

        [SupportedOSPlatform("macos")]
        [SupportedOSPlatform("ios")]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static IntPtr CompileLibraryApple(IntPtr device, string mslSource, out string? errorMessage)
        {
            errorMessage = null;
            IntPtr pool = AutoreleasePoolPushNative();
            try
            {
                IntPtr nsSource = CreateNsString(mslSource);
                IntPtr nsError = IntPtr.Zero;
                IntPtr library = MsgSend_IntPtr_IntPtr_IntPtr_RefIntPtr(
                    device,
                    AppleSelectors.NewLibraryWithSourceOptionsError,
                    nsSource,
                    IntPtr.Zero,
                    ref nsError);

                if (nsError != IntPtr.Zero)
                {
                    IntPtr descNs = MsgSend_IntPtr(nsError, AppleSelectors.LocalizedDescription);
                    errorMessage = ReadNsString(descNs);
                }

                return library;
            }
            finally
            {
                AutoreleasePoolPopNative(pool);
            }
        }

        [SupportedOSPlatform("macos")]
        [SupportedOSPlatform("ios")]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static IntPtr GetFunctionApple(IntPtr library, string functionName)
        {
            IntPtr pool = AutoreleasePoolPushNative();
            try
            {
                IntPtr nsName = CreateNsString(functionName);
                return MsgSend_IntPtr_IntPtr(library, AppleSelectors.NewFunctionWithName, nsName);
            }
            finally
            {
                AutoreleasePoolPopNative(pool);
            }
        }

        [SupportedOSPlatform("macos")]
        [SupportedOSPlatform("ios")]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static IntPtr CreateComputePipelineStateApple(IntPtr device, IntPtr function, out string? errorMessage)
        {
            errorMessage = null;
            IntPtr pool = AutoreleasePoolPushNative();
            try
            {
                IntPtr nsError = IntPtr.Zero;
                IntPtr pso = MsgSend_IntPtr_IntPtr_RefIntPtr(
                    device,
                    AppleSelectors.NewComputePipelineStateWithFunctionError,
                    function,
                    ref nsError);

                if (nsError != IntPtr.Zero)
                {
                    IntPtr descNs = MsgSend_IntPtr(nsError, AppleSelectors.LocalizedDescription);
                    errorMessage = ReadNsString(descNs);
                }

                return pso;
            }
            finally
            {
                AutoreleasePoolPopNative(pool);
            }
        }

        [SupportedOSPlatform("macos")]
        [SupportedOSPlatform("ios")]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static nuint GetMaxTotalThreadsPerThreadgroupApple(IntPtr pipelineState)
        {
            return MsgSend_NUInt(pipelineState, AppleSelectors.MaxTotalThreadsPerThreadgroup);
        }

        [SupportedOSPlatform("macos")]
        [SupportedOSPlatform("ios")]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static nuint GetThreadExecutionWidthApple(IntPtr pipelineState)
        {
            return MsgSend_NUInt(pipelineState, AppleSelectors.ThreadExecutionWidth);
        }

        [SupportedOSPlatform("macos")]
        [SupportedOSPlatform("ios")]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static IntPtr CreateCommandBufferApple(IntPtr commandQueue)
        {
            IntPtr pool = AutoreleasePoolPushNative();
            try
            {
                IntPtr cb = MsgSend_IntPtr(commandQueue, AppleSelectors.CommandBuffer);
                if (cb == IntPtr.Zero)
                    throw new InvalidOperationException("Failed to create MTLCommandBuffer.");
                return ObjcRetainNative(cb);
            }
            finally
            {
                AutoreleasePoolPopNative(pool);
            }
        }

        [SupportedOSPlatform("macos")]
        [SupportedOSPlatform("ios")]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static IntPtr CreateComputeCommandEncoderApple(IntPtr commandBuffer)
        {
            IntPtr pool = AutoreleasePoolPushNative();
            try
            {
                IntPtr enc = MsgSend_IntPtr(commandBuffer, AppleSelectors.ComputeCommandEncoder);
                if (enc == IntPtr.Zero)
                    throw new InvalidOperationException("Failed to create MTLComputeCommandEncoder.");
                return ObjcRetainNative(enc);
            }
            finally
            {
                AutoreleasePoolPopNative(pool);
            }
        }

        [SupportedOSPlatform("macos")]
        [SupportedOSPlatform("ios")]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void SetComputePipelineStateApple(IntPtr encoder, IntPtr pipelineState)
        {
            MsgSend_Void_IntPtr(encoder, AppleSelectors.SetComputePipelineState, pipelineState);
        }

        [SupportedOSPlatform("macos")]
        [SupportedOSPlatform("ios")]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void SetBufferApple(IntPtr encoder, IntPtr buffer, nuint offset, nuint index)
        {
            MsgSend_Void_IntPtr_NUInt_NUInt(encoder, AppleSelectors.SetBufferOffsetAtIndex, buffer, offset, index);
        }

        [SupportedOSPlatform("macos")]
        [SupportedOSPlatform("ios")]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void SetBytesApple(IntPtr encoder, ReadOnlySpan<byte> data, nuint index)
        {
            if (data.IsEmpty) return;
            fixed (byte* pData = data)
            {
                MsgSend_Void_IntPtr_NUInt_NUInt(encoder, AppleSelectors.SetBytesLengthAtIndex, (IntPtr)pData, (nuint)data.Length, index);
            }
        }

        [SupportedOSPlatform("macos")]
        [SupportedOSPlatform("ios")]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void DispatchThreadgroupsApple(IntPtr encoder, MTLSize threadgroupsPerGrid, MTLSize threadsPerThreadgroup)
        {
            MsgSend_Void_MTLSize_MTLSize(
                encoder,
                AppleSelectors.DispatchThreadgroupsThreadsPerThreadgroup,
                threadgroupsPerGrid,
                threadsPerThreadgroup);
        }

        [SupportedOSPlatform("macos")]
        [SupportedOSPlatform("ios")]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void DispatchThreadsApple(IntPtr encoder, MTLSize threadsPerGrid, MTLSize threadsPerThreadgroup)
        {
            MsgSend_Void_MTLSize_MTLSize(
                encoder,
                AppleSelectors.DispatchThreadsThreadsPerThreadgroup,
                threadsPerGrid,
                threadsPerThreadgroup);
        }

        [SupportedOSPlatform("macos")]
        [SupportedOSPlatform("ios")]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void EndEncodingApple(IntPtr encoder)
        {
            IntPtr pool = AutoreleasePoolPushNative();
            try
            {
                MsgSend_Void(encoder, AppleSelectors.EndEncoding);
            }
            finally
            {
                AutoreleasePoolPopNative(pool);
            }
        }

        [SupportedOSPlatform("macos")]
        [SupportedOSPlatform("ios")]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void CommitApple(IntPtr commandBuffer)
        {
            IntPtr pool = AutoreleasePoolPushNative();
            try
            {
                MsgSend_Void(commandBuffer, AppleSelectors.Commit);
            }
            finally
            {
                AutoreleasePoolPopNative(pool);
            }
        }

        [SupportedOSPlatform("macos")]
        [SupportedOSPlatform("ios")]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void WaitUntilCompletedApple(IntPtr commandBuffer)
        {
            IntPtr pool = AutoreleasePoolPushNative();
            try
            {
                MsgSend_Void(commandBuffer, AppleSelectors.WaitUntilCompleted);
            }
            finally
            {
                AutoreleasePoolPopNative(pool);
            }
        }

        [SupportedOSPlatform("macos")]
        [SupportedOSPlatform("ios")]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static IntPtr CreateNsString(string text)
        {
            byte[] utf8 = System.Text.Encoding.UTF8.GetBytes(text + "\0");
            fixed (byte* pUtf8 = utf8)
            {
                return MsgSend_IntPtr_IntPtr(AppleSelectors.NsStringClass, AppleSelectors.StringWithUtf8String, (IntPtr)pUtf8);
            }
        }

        [SupportedOSPlatform("macos")]
        [SupportedOSPlatform("ios")]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static string? ReadNsString(IntPtr nsString)
        {
            if (nsString == IntPtr.Zero) return null;
            IntPtr utf8Ptr = MsgSend_IntPtr(nsString, AppleSelectors.Utf8String);
            return Marshal.PtrToStringUTF8(utf8Ptr);
        }
    }
}
