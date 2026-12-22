using System;
using System.Runtime.InteropServices;
using System.Threading;

namespace Glacier.Gpu.Drivers;

/// <summary>
/// Centralized DllImport resolver for native GPU drivers (NVIDIA CUDA, AMD HIP, Vulkan).
/// Ensures seamless dynamic library resolution across Windows and Linux.
/// </summary>
public static class NativeDriverResolver
{
    private static int _registered;

    public static void EnsureRegistered()
    {
        if (Interlocked.Exchange(ref _registered, 1) == 0)
        {
            try
            {
                NativeLibrary.SetDllImportResolver(typeof(NativeDriverResolver).Assembly, Resolve);
            }
            catch (InvalidOperationException)
            {
                // Ignore if already set
            }
        }
    }

    internal static bool TryLoadHipLibrary(out IntPtr handle)
    {
        if (OperatingSystem.IsWindows())
        {
            var asm = typeof(NativeDriverResolver).Assembly;
            if (NativeLibrary.TryLoad("amdhip64_7.dll", asm, DllImportSearchPath.System32, out handle) ||
                NativeLibrary.TryLoad("amdhip64_6.dll", asm, DllImportSearchPath.System32, out handle) ||
                NativeLibrary.TryLoad("amdhip64.dll", asm, DllImportSearchPath.System32, out handle))
            {
                return handle != IntPtr.Zero;
            }
        }
        else if (RuntimeInformation.IsOSPlatform(OSPlatform.Linux))
        {
            if (NativeLibrary.TryLoad("libamdhip64.so", out handle) ||
                NativeLibrary.TryLoad("libamdhip64.so.7", out handle) ||
                NativeLibrary.TryLoad("libamdhip64.so.6", out handle) ||
                NativeLibrary.TryLoad("/usr/lib64/libamdhip64.so", out handle) ||
                NativeLibrary.TryLoad("/usr/lib64/libamdhip64.so.7", out handle) ||
                NativeLibrary.TryLoad("/opt/rocm/lib/libamdhip64.so", out handle) ||
                NativeLibrary.TryLoad("/opt/rocm-7.2.0/lib/libamdhip64.so", out handle))
            {
                return handle != IntPtr.Zero;
            }
        }

        handle = IntPtr.Zero;
        return false;
    }

    internal static bool TryLoadXrtLibrary(out IntPtr handle)
    {
        var asm = typeof(NativeDriverResolver).Assembly;
        if (OperatingSystem.IsWindows())
        {
            if (NativeLibrary.TryLoad("xrt_coreutil.dll", asm, DllImportSearchPath.System32, out handle) ||
                NativeLibrary.TryLoad("xrt_coreutil.dll", asm, null, out handle))
            {
                return handle != IntPtr.Zero;
            }
        }
        else if (RuntimeInformation.IsOSPlatform(OSPlatform.Linux))
        {
            if (NativeLibrary.TryLoad("libxrt_coreutil.so.2", out handle) ||
                NativeLibrary.TryLoad("libxrt_coreutil.so", out handle) ||
                NativeLibrary.TryLoad("/opt/xilinx/xrt/lib/libxrt_coreutil.so.2", out handle) ||
                NativeLibrary.TryLoad("/opt/xilinx/xrt/lib/libxrt_coreutil.so", out handle) ||
                NativeLibrary.TryLoad("/usr/lib64/libxrt_coreutil.so.2", out handle) ||
                NativeLibrary.TryLoad("/usr/lib/x86_64-linux-gnu/libxrt_coreutil.so.2", out handle))
            {
                return handle != IntPtr.Zero;
            }
        }

        handle = IntPtr.Zero;
        return false;
    }

    private static IntPtr Resolve(string libraryName, System.Reflection.Assembly assembly, DllImportSearchPath? searchPath)
    {
        if (libraryName == "nvcuda.dll")
        {
            if (OperatingSystem.IsWindows())
            {
                if (NativeLibrary.TryLoad("nvcuda.dll", assembly, DllImportSearchPath.System32, out IntPtr handle))
                    return handle;
            }
            else if (RuntimeInformation.IsOSPlatform(OSPlatform.Linux))
            {
                if (NativeLibrary.TryLoad("libcuda.so.1", assembly, searchPath, out IntPtr handle) ||
                    NativeLibrary.TryLoad("libcuda.so", assembly, searchPath, out handle))
                    return handle;
            }
        }
        else if (libraryName == "amdhip64.dll")
        {
            if (OperatingSystem.IsWindows())
            {
                if (NativeLibrary.TryLoad("amdhip64_7.dll", assembly, DllImportSearchPath.System32, out IntPtr handle) ||
                    NativeLibrary.TryLoad("amdhip64_6.dll", assembly, DllImportSearchPath.System32, out handle) ||
                    NativeLibrary.TryLoad("amdhip64.dll", assembly, DllImportSearchPath.System32, out handle))
                    return handle;
            }
            else if (RuntimeInformation.IsOSPlatform(OSPlatform.Linux))
            {
                if (NativeLibrary.TryLoad("libamdhip64.so", assembly, searchPath, out IntPtr handle) ||
                    NativeLibrary.TryLoad("libamdhip64.so.7", assembly, searchPath, out handle) ||
                    NativeLibrary.TryLoad("libamdhip64.so.6", assembly, searchPath, out handle) ||
                    NativeLibrary.TryLoad("/usr/lib64/libamdhip64.so", assembly, searchPath, out handle) ||
                    NativeLibrary.TryLoad("/usr/lib64/libamdhip64.so.7", assembly, searchPath, out handle) ||
                    NativeLibrary.TryLoad("/opt/rocm/lib/libamdhip64.so", assembly, searchPath, out handle) ||
                    NativeLibrary.TryLoad("/opt/rocm-7.2.0/lib/libamdhip64.so", assembly, searchPath, out handle))
                    return handle;
            }
        }
        else if (libraryName == "vulkan-1.dll")
        {
            if (OperatingSystem.IsWindows())
            {
                if (NativeLibrary.TryLoad("vulkan-1.dll", assembly, DllImportSearchPath.System32, out IntPtr handle))
                    return handle;
            }
            else if (RuntimeInformation.IsOSPlatform(OSPlatform.Linux))
            {
                if (NativeLibrary.TryLoad("libvulkan.so.1", assembly, searchPath, out IntPtr handle) ||
                    NativeLibrary.TryLoad("libvulkan.so", assembly, searchPath, out handle))
                    return handle;
            }
        }
        else if (libraryName == "xrt_coreutil.dll")
        {
            if (TryLoadXrtLibrary(out IntPtr handle))
                return handle;
        }
        return IntPtr.Zero;
    }
}
