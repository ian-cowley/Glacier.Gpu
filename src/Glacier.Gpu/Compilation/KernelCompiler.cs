using System;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Text.RegularExpressions;

namespace Glacier.Gpu.Compilation;

/// <summary>
/// Compiles PTX assembly into hardware SASS binaries (.cubin) using ptxas or driver JIT.
/// </summary>
public static partial class KernelCompiler
{
    private static readonly string[] PossiblePtxasPaths =
    {
        @"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\ptxas.exe",
        @"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\ptxas.exe",
        @"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\ptxas.exe",
        @"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\ptxas.exe",
        @"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\ptxas.exe",
        @"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\ptxas.exe",
        @"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin\ptxas.exe",
        @"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0\bin\ptxas.exe",
        "/usr/local/cuda/bin/ptxas",
        "/usr/bin/ptxas"
    };

    [GeneratedRegex("^sm_[0-9]+[a-z]?$", RegexOptions.CultureInvariant)]
    private static partial Regex ValidTargetArchRegex();

    private static readonly Lazy<string?> CachedPtxasPath = new(LocatePtxasUncached);

    public static string? LocatePtxas() => CachedPtxasPath.Value;

    public static bool IsValidTargetArch(string? targetArch) =>
        !string.IsNullOrEmpty(targetArch) && ValidTargetArchRegex().IsMatch(targetArch);

    private static string? LocatePtxasUncached()
    {
        string? cudaPath = Environment.GetEnvironmentVariable("CUDA_PATH");
        if (!string.IsNullOrWhiteSpace(cudaPath) && Path.IsPathFullyQualified(cudaPath))
        {
            string exe = OperatingSystem.IsWindows() ? "ptxas.exe" : "ptxas";
            string candidate = Path.Combine(cudaPath, "bin", exe);
            if (File.Exists(candidate)) return candidate;
        }

        foreach (var path in PossiblePtxasPaths)
        {
            if (Path.IsPathFullyQualified(path) && File.Exists(path)) return path;
        }

        string? pathEnv = Environment.GetEnvironmentVariable("PATH");
        if (!string.IsNullOrEmpty(pathEnv))
        {
            string exe = OperatingSystem.IsWindows() ? "ptxas.exe" : "ptxas";
            foreach (string rawDir in pathEnv.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                if (!Path.IsPathFullyQualified(rawDir)) continue;
                try
                {
                    string candidate = Path.Combine(rawDir, exe);
                    if (File.Exists(candidate)) return candidate;
                }
                catch (ArgumentException)
                {
                    // Skip malformed PATH entries
                }
            }
        }

        return null;
    }

    /// <summary>
    /// Aligns both <c>.version</c> and <c>.target</c> PTX header directives with <paramref name="targetArch"/>
    /// so PTX ISA minimum version requirements are satisfied across Turing (sm_75), Ampere (sm_80/86), Ada (sm_89), Hopper (sm_90), and Blackwell (sm_100/120).
    /// </summary>
    public static string NormalizePtxDirectives(string ptxCode, string targetArch)
    {
        ArgumentNullException.ThrowIfNull(ptxCode);
        if (!IsValidTargetArch(targetArch))
            return ptxCode;

        ReadOnlySpan<char> numSpan = targetArch.AsSpan(3);
        if (numSpan.Length > 0 && char.IsAsciiLetterLower(numSpan[^1]))
        {
            numSpan = numSpan[..^1];
        }

        string requiredPtxVersion = "7.5";
        if (int.TryParse(numSpan, out int smNum))
        {
            if (smNum >= 100)
                requiredPtxVersion = "8.7";
            else if (smNum >= 89)
                requiredPtxVersion = "8.0";
            else if (smNum >= 75)
                requiredPtxVersion = "7.5";
            else
                requiredPtxVersion = "7.0";
        }

        ptxCode = ReplaceHeaderDirective(ptxCode, ".version ", requiredPtxVersion);
        ptxCode = ReplaceHeaderDirective(ptxCode, ".target ", targetArch);
        return ptxCode;
    }

    /// <summary>
    /// Compiles PTX into SASS cubin machine code. If ptxas is unavailable, returns null-terminated UTF8 PTX bytes for driver JIT.
    /// </summary>
    public static byte[] CompileOrPreparePtx(string ptxCode, string targetArch = "sm_89")
    {
        ArgumentNullException.ThrowIfNull(ptxCode);
        if (!IsValidTargetArch(targetArch))
            throw new ArgumentException($"Invalid CUDA target architecture '{targetArch}'. Expected format '^sm_[0-9]+[a-z]?$'.", nameof(targetArch));

        ptxCode = NormalizePtxDirectives(ptxCode, targetArch);

        string? ptxas = LocatePtxas();
        if (ptxas == null)
        {
            return Encoding.UTF8.GetBytes(ptxCode + "\0");
        }

        string tempDir = Path.Combine(Path.GetTempPath(), "GlacierGpu_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);

        string ptxFile = Path.Combine(tempDir, "kernel.ptx");
        string cubinFile = Path.Combine(tempDir, "kernel.cubin");

        try
        {
            File.WriteAllText(ptxFile, ptxCode);

            var psi = new ProcessStartInfo
            {
                FileName = ptxas,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true
            };
            psi.ArgumentList.Add($"--gpu-name={targetArch}");
            psi.ArgumentList.Add("-o");
            psi.ArgumentList.Add(cubinFile);
            psi.ArgumentList.Add(ptxFile);

            using var proc = Process.Start(psi);
            if (proc != null)
            {
                var stdOutTask = proc.StandardOutput.ReadToEndAsync();
                var stdErrTask = proc.StandardError.ReadToEndAsync();

                if (proc.WaitForExit(10_000))
                {
                    _ = stdOutTask.GetAwaiter().GetResult();
                    string stdErr = stdErrTask.GetAwaiter().GetResult();
                    if (proc.ExitCode == 0 && File.Exists(cubinFile))
                    {
                        return File.ReadAllBytes(cubinFile);
                    }
                    if (!string.IsNullOrWhiteSpace(stdErr))
                    {
                        System.Diagnostics.Trace.TraceWarning($"[KernelCompiler] ptxas exited with {proc.ExitCode}: {stdErr.Trim()}");
                    }
                }
                else
                {
                    try
                    {
                        proc.Kill(entireProcessTree: true);
                        proc.WaitForExit(2_000);
                    }
                    catch (Exception ex) when (ex is InvalidOperationException or System.ComponentModel.Win32Exception or NotSupportedException)
                    {
                        System.Diagnostics.Trace.TraceWarning($"[KernelCompiler] Failed to stop ptxas process: {ex.Message}");
                    }
                }
            }
        }
        catch (Exception ex) when (ex is InvalidOperationException or IOException or System.ComponentModel.Win32Exception or UnauthorizedAccessException)
        {
            System.Diagnostics.Trace.TraceWarning($"[KernelCompiler] Offline ptxas compilation failed, falling back to driver JIT: {ex.Message}");
        }
        finally
        {
            try
            {
                if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                System.Diagnostics.Trace.TraceWarning($"[KernelCompiler] Temp directory cleanup warning for '{tempDir}': {ex.Message}");
            }
        }

        return Encoding.UTF8.GetBytes(ptxCode + "\0");
    }

    private static string ReplaceHeaderDirective(string ptxCode, string directivePrefix, string newValue)
    {
        int searchStart = 0;
        while (searchStart < ptxCode.Length)
        {
            int idx = ptxCode.IndexOf(directivePrefix, searchStart, StringComparison.Ordinal);
            if (idx < 0) return ptxCode;

            bool atLineStart = idx == 0 || ptxCode[idx - 1] == '\n' || ptxCode[idx - 1] == '\r';
            if (atLineStart)
            {
                int lineEnd = ptxCode.IndexOfAny(['\r', '\n'], idx);
                if (lineEnd < 0)
                {
                    return string.Concat(ptxCode.AsSpan(0, idx), directivePrefix, newValue);
                }

                return string.Concat(ptxCode.AsSpan(0, idx), directivePrefix, newValue, ptxCode.AsSpan(lineEnd));
            }

            searchStart = idx + directivePrefix.Length;
        }

        return ptxCode;
    }
}
