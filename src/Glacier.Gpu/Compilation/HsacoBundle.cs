// <copyright file="HsacoBundle.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Gpu.Compilation;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Text;
using Glacier.Gpu.Engines;

/// <summary>
/// AMDGPU ELF Code Object ABI version encoded in <c>e_ident[EI_ABIVERSION]</c>.
/// </summary>
public enum HsacoCodeObjectVersion
{
    /// <summary>Unrecognized or non-AMDGPU ELF ABI version.</summary>
    Unknown = 0,

    /// <summary>Code Object V4 (<c>EI_ABIVERSION == 2</c>, ROCm 5.x / legacy HIP 5.7).</summary>
    CodeObjectV4 = 4,

    /// <summary>Code Object V5 (<c>EI_ABIVERSION == 3</c>, ROCm 6.x/7.x and Windows <c>amdhip64_6/7.dll</c>).</summary>
    CodeObjectV5 = 5,

    /// <summary>Code Object V6 (<c>EI_ABIVERSION &gt;= 4</c>, ROCm 7.2 default; fails on Windows with error 303).</summary>
    CodeObjectV6 = 6
}

/// <summary>
/// Describes a single target code object entry inside an HSACO file or Clang Offload Bundle.
/// </summary>
public sealed record HsacoCodeObjectEntry(
    string Triple,
    string TargetArch,
    ulong Offset,
    ulong Size,
    int WarpSize,
    HsacoCodeObjectVersion CodeObjectVersion,
    bool IsValidElf);

/// <summary>
/// Parsed metadata for a single-target HSACO ELF or multi-arch <c>__CLANG_OFFLOAD_BUNDLE__</c>.
/// </summary>
public sealed record HsacoBundleInfo(
    bool IsBundled,
    IReadOnlyList<HsacoCodeObjectEntry> Entries,
    bool HasCodeObjectV5,
    bool ContainsCodeObjectV6);

/// <summary>
/// Compatibility diagnostic returned by <see cref="HsacoBundle.ValidateCov5"/>.
/// </summary>
public sealed record HsacoValidationResult(
    bool IsValid,
    bool IsWindowsCompatible,
    bool SupportsTargetArch,
    string? MatchedTriple,
    HsacoCodeObjectVersion CodeObjectVersion,
    string DiagnosticMessage);

/// <summary>
/// Pure-C#, Native-AOT-safe utilities for inspecting, validating, extracting, and assembling
/// multi-architecture AMD Code Object V5 (<c>.hsaco</c> / <c>__CLANG_OFFLOAD_BUNDLE__</c>) binaries.
/// </summary>
public static class HsacoBundle
{
    private const int ClangOffloadMagicLength = 24;
    private static ReadOnlySpan<byte> ClangOffloadMagic => "__CLANG_OFFLOAD_BUNDLE__"u8;
    private const ushort ElfMachineAmdGpu = 224; // EM_AMDGPU (0xE0)
    private const int ElfHeaderMinBytes = 64;
    private const ulong BundlePageAlignment = 4096;

    /// <summary>
    /// Parses a raw <c>.hsaco</c> image (either a multi-arch <c>__CLANG_OFFLOAD_BUNDLE__</c> or a single-target AMDGPU ELF).
    /// Throws <see cref="InvalidDataException"/> or <see cref="ArgumentException"/> on malformed input.
    /// </summary>
    public static HsacoBundleInfo Inspect(ReadOnlySpan<byte> image)
    {
        if (!TryInspect(image, out HsacoBundleInfo? info, out string? error))
            throw new InvalidDataException(error ?? "Invalid HSACO image.");

        return info!;
    }

    /// <summary>
    /// Attempts to parse a raw <c>.hsaco</c> image without throwing.
    /// </summary>
    public static bool TryInspect(ReadOnlySpan<byte> image, out HsacoBundleInfo? info)
        => TryInspect(image, out info, out _);

    private static bool TryInspect(ReadOnlySpan<byte> image, out HsacoBundleInfo? info, out string? error)
    {
        info = null;
        error = null;

        if (image.IsEmpty)
        {
            error = "HSACO image is empty.";
            return false;
        }

        if (image.Length >= ClangOffloadMagicLength && image[..ClangOffloadMagicLength].SequenceEqual(ClangOffloadMagic))
        {
            return TryParseBundle(image, out info, out error);
        }

        if (IsElfHeader(image))
        {
            if (!TryParseElfInfo(image, out HsacoCodeObjectVersion cov, out string arch, out int warpSize))
            {
                error = "ELF image is not a valid 64-bit AMDGPU code object.";
                return false;
            }

            var entry = new HsacoCodeObjectEntry(
                Triple: string.IsNullOrEmpty(arch) ? "amdgcn-amd-amdhsa" : $"hipv4-amdgcn-amd-amdhsa--{arch}",
                TargetArch: arch,
                Offset: 0,
                Size: (ulong)image.Length,
                WarpSize: warpSize,
                CodeObjectVersion: cov,
                IsValidElf: true);

            info = new HsacoBundleInfo(
                IsBundled: false,
                Entries: [entry],
                HasCodeObjectV5: cov == HsacoCodeObjectVersion.CodeObjectV5,
                ContainsCodeObjectV6: cov == HsacoCodeObjectVersion.CodeObjectV6);
            return true;
        }

        error = "Unrecognized HSACO format: expected __CLANG_OFFLOAD_BUNDLE__ or ELF magic.";
        return false;
    }

    /// <summary>
    /// Checks whether <paramref name="image"/> contains a valid AMDGPU code object targeting <paramref name="targetArch"/> (e.g. <c>gfx1150</c>).
    /// </summary>
    public static bool ContainsTarget(ReadOnlySpan<byte> image, string targetArch)
    {
        if (string.IsNullOrWhiteSpace(targetArch))
            return false;

        return TryGetTargetSlice(image, targetArch, out _);
    }

    /// <summary>
    /// Extracts the single-architecture AMDGPU ELF slice matching <paramref name="targetArch"/> from a bundle or single-ELF HSACO.
    /// </summary>
    public static bool TryGetTargetSlice(ReadOnlySpan<byte> image, string targetArch, out ReadOnlySpan<byte> elfSlice)
    {
        elfSlice = default;
        if (string.IsNullOrWhiteSpace(targetArch) || !TryInspect(image, out HsacoBundleInfo? info, out _) || info is null)
            return false;

        string normalized = NormalizeArchToken(targetArch);
        foreach (HsacoCodeObjectEntry entry in info.Entries)
        {
            if (!entry.IsValidElf || entry.Size == 0)
                continue;

            if (MatchesArch(entry.TargetArch, normalized))
            {
                if (entry.Offset > (ulong)image.Length || entry.Size > (ulong)image.Length - entry.Offset)
                    return false;

                elfSlice = image.Slice((int)entry.Offset, (int)entry.Size);
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// Extracts a single-architecture AMDGPU ELF byte array for <paramref name="targetArch"/>.
    /// </summary>
    public static byte[] ExtractTargetElf(ReadOnlySpan<byte> image, string targetArch)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(targetArch);
        if (!TryGetTargetSlice(image, targetArch, out ReadOnlySpan<byte> slice))
            throw new KeyNotFoundException($"HSACO image does not contain an AMDGPU ELF code object for '{targetArch}'.");

        return slice.ToArray();
    }

    /// <summary>
    /// Validates whether an HSACO image is safe for Code Object V5 execution across Windows (<c>amdhip64_6/7.dll</c>) and Linux ROCm,
    /// optionally checking presence of a specific <paramref name="targetArch"/>.
    /// </summary>
    public static HsacoValidationResult ValidateCov5(ReadOnlySpan<byte> image, string? targetArch = null)
    {
        if (!TryInspect(image, out HsacoBundleInfo? info, out string? error) || info is null)
        {
            return new HsacoValidationResult(
                IsValid: false,
                IsWindowsCompatible: false,
                SupportsTargetArch: false,
                MatchedTriple: null,
                CodeObjectVersion: HsacoCodeObjectVersion.Unknown,
                DiagnosticMessage: error ?? "Invalid HSACO image.");
        }

        HsacoCodeObjectEntry? matched = null;
        string? normalized = string.IsNullOrWhiteSpace(targetArch) ? null : NormalizeArchToken(targetArch);

        foreach (HsacoCodeObjectEntry entry in info.Entries)
        {
            if (!entry.IsValidElf || entry.Size == 0)
                continue;

            if (normalized is null)
            {
                matched = entry;
                break;
            }

            if (MatchesArch(entry.TargetArch, normalized))
            {
                matched = entry;
                break;
            }
        }

        bool supportsArch = normalized is null ? matched is not null : matched is not null;
        HsacoCodeObjectVersion cov = matched?.CodeObjectVersion ?? (info.HasCodeObjectV5 ? HsacoCodeObjectVersion.CodeObjectV5 : HsacoCodeObjectVersion.Unknown);
        bool winCompat = !info.ContainsCodeObjectV6 && cov is HsacoCodeObjectVersion.CodeObjectV5 or HsacoCodeObjectVersion.CodeObjectV4;

        string diag;
        if (info.ContainsCodeObjectV6)
        {
            diag = "HSACO contains Code Object V6 (EI_ABIVERSION >= 4), which fails on Windows amdhip64*.dll with hipErrorSharedObjectInitFailed (303). Recompile with -mcode-object-version=5.";
        }
        else if (!supportsArch)
        {
            diag = $"HSACO does not contain a code object for target '{targetArch}'.";
        }
        else if (!winCompat)
        {
            diag = $"Unsupported or unrecognized AMDGPU code object version ({cov}).";
        }
        else
        {
            diag = matched is not null
                ? $"Valid {cov} AMDGPU code object ({matched.Triple}, Wave{matched.WarpSize})."
                : $"Valid {cov} multi-arch HSACO bundle.";
        }

        return new HsacoValidationResult(
            IsValid: supportsArch && winCompat,
            IsWindowsCompatible: winCompat,
            SupportsTargetArch: supportsArch,
            MatchedTriple: matched?.Triple,
            CodeObjectVersion: cov,
            DiagnosticMessage: diag);
    }

    /// <summary>
    /// Assembles a 4096-byte-aligned multi-architecture <c>__CLANG_OFFLOAD_BUNDLE__</c> from individual AMDGPU ELF payloads.
    /// Automatically prepends an empty <c>host-x86_64-unknown-linux-gnu-</c> entry matching <c>clang-offload-bundler</c> layout.
    /// </summary>
    public static byte[] CreateBundle(ReadOnlySpan<(string TargetArchOrTriple, ReadOnlyMemory<byte> ElfBytes)> targets, bool includeHostEntry = true)
    {
        if (targets.IsEmpty)
            throw new ArgumentException("At least one target ELF entry is required.", nameof(targets));

        var normalizedTargets = new List<(string Triple, ReadOnlyMemory<byte> Bytes)>(targets.Length + 1);
        if (includeHostEntry)
        {
            normalizedTargets.Add(("host-x86_64-unknown-linux-gnu-", ReadOnlyMemory<byte>.Empty));
        }

        foreach (var (archOrTriple, elfBytes) in targets)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(archOrTriple);
            if (!IsElfHeader(elfBytes.Span))
                throw new ArgumentException($"Target '{archOrTriple}' does not contain a valid ELF header.", nameof(targets));

            string triple = archOrTriple.Contains("amdgcn", StringComparison.OrdinalIgnoreCase)
                ? archOrTriple
                : $"hipv4-amdgcn-amd-amdhsa--{NormalizeArchToken(archOrTriple)}";
            normalizedTargets.Add((triple, elfBytes));
        }

        int headerSize = ClangOffloadMagicLength + sizeof(ulong);
        foreach (var (triple, _) in normalizedTargets)
        {
            headerSize += (sizeof(ulong) * 3) + Encoding.ASCII.GetByteCount(triple);
        }

        ulong firstPayloadOffset = AlignUp((ulong)headerSize, BundlePageAlignment);
        ulong cursor = firstPayloadOffset;
        var offsets = new ulong[normalizedTargets.Count];
        for (int i = 0; i < normalizedTargets.Count; i++)
        {
            int len = normalizedTargets[i].Bytes.Length;
            if (len == 0)
            {
                offsets[i] = firstPayloadOffset;
            }
            else
            {
                offsets[i] = cursor;
                cursor = AlignUp(cursor + (ulong)len, BundlePageAlignment);
            }
        }

        ulong totalSize = cursor;
        byte[] output = new byte[checked((int)totalSize)];
        Span<byte> dst = output;

        ClangOffloadMagic.CopyTo(dst);
        int pos = ClangOffloadMagicLength;
        BinaryPrimitives.WriteUInt64LittleEndian(dst.Slice(pos, 8), (ulong)normalizedTargets.Count);
        pos += 8;

        for (int i = 0; i < normalizedTargets.Count; i++)
        {
            var (triple, bytes) = normalizedTargets[i];
            byte[] tripleBytes = Encoding.ASCII.GetBytes(triple);
            BinaryPrimitives.WriteUInt64LittleEndian(dst.Slice(pos, 8), offsets[i]);
            BinaryPrimitives.WriteUInt64LittleEndian(dst.Slice(pos + 8, 8), (ulong)bytes.Length);
            BinaryPrimitives.WriteUInt64LittleEndian(dst.Slice(pos + 16, 8), (ulong)tripleBytes.Length);
            pos += 24;
            tripleBytes.CopyTo(dst.Slice(pos, tripleBytes.Length));
            pos += tripleBytes.Length;

            if (!bytes.IsEmpty)
            {
                bytes.Span.CopyTo(dst.Slice((int)offsets[i], bytes.Length));
            }
        }

        return output;
    }

    private static bool TryParseBundle(ReadOnlySpan<byte> image, out HsacoBundleInfo? info, out string? error)
    {
        info = null;
        error = null;

        if (image.Length < ClangOffloadMagicLength + 8)
        {
            error = "Truncated __CLANG_OFFLOAD_BUNDLE__ header.";
            return false;
        }

        ulong count = BinaryPrimitives.ReadUInt64LittleEndian(image.Slice(ClangOffloadMagicLength, 8));
        if (count == 0 || count > 1024)
        {
            error = $"Invalid offload bundle entry count: {count}.";
            return false;
        }

        int pos = ClangOffloadMagicLength + 8;
        var entries = new List<HsacoCodeObjectEntry>((int)count);
        bool hasCov5 = false;
        bool hasCov6 = false;

        for (ulong i = 0; i < count; i++)
        {
            if (pos + 24 > image.Length)
            {
                error = "Truncated offload bundle entry metadata.";
                return false;
            }

            ulong offset = BinaryPrimitives.ReadUInt64LittleEndian(image.Slice(pos, 8));
            ulong size = BinaryPrimitives.ReadUInt64LittleEndian(image.Slice(pos + 8, 8));
            ulong tripleLen = BinaryPrimitives.ReadUInt64LittleEndian(image.Slice(pos + 16, 8));
            pos += 24;

            if (tripleLen > 4096 || pos + (int)tripleLen > image.Length)
            {
                error = "Invalid or truncated offload bundle triple string.";
                return false;
            }

            string triple = Encoding.ASCII.GetString(image.Slice(pos, (int)tripleLen));
            pos += (int)tripleLen;

            string arch = ExtractArchFromTriple(triple);
            int warpSize = string.IsNullOrEmpty(arch) ? 0 : AmdRdnaEngine.ResolveWarpSizeFromArch(arch, arch);
            HsacoCodeObjectVersion cov = HsacoCodeObjectVersion.Unknown;
            bool validElf = false;

            if (size > 0)
            {
                if (offset > (ulong)image.Length || size > (ulong)image.Length - offset)
                {
                    error = $"Offload bundle entry '{triple}' points outside image bounds.";
                    return false;
                }

                ReadOnlySpan<byte> slice = image.Slice((int)offset, (int)size);
                validElf = TryParseElfInfo(slice, out cov, out string elfArch, out int elfWarp);
                if (string.IsNullOrEmpty(arch)) arch = elfArch;
                if (warpSize == 0) warpSize = elfWarp;

                if (cov == HsacoCodeObjectVersion.CodeObjectV5) hasCov5 = true;
                if (cov == HsacoCodeObjectVersion.CodeObjectV6) hasCov6 = true;
            }

            entries.Add(new HsacoCodeObjectEntry(
                Triple: triple,
                TargetArch: arch,
                Offset: offset,
                Size: size,
                WarpSize: warpSize,
                CodeObjectVersion: cov,
                IsValidElf: validElf));
        }

        info = new HsacoBundleInfo(
            IsBundled: true,
            Entries: entries,
            HasCodeObjectV5: hasCov5,
            ContainsCodeObjectV6: hasCov6);
        return true;
    }

    private static bool TryParseElfInfo(
        ReadOnlySpan<byte> elf,
        out HsacoCodeObjectVersion cov,
        out string arch,
        out int warpSize)
    {
        cov = HsacoCodeObjectVersion.Unknown;
        arch = string.Empty;
        warpSize = 32;

        if (!IsElfHeader(elf) || elf.Length < ElfHeaderMinBytes)
            return false;

        byte elfClass = elf[4]; // 2 = ELF64
        if (elfClass != 2)
            return false;

        ushort eMachine = BinaryPrimitives.ReadUInt16LittleEndian(elf.Slice(18, 2));
        if (eMachine != ElfMachineAmdGpu)
            return false;

        byte abiVersion = elf[8]; // EI_ABIVERSION
        cov = abiVersion switch
        {
            2 => HsacoCodeObjectVersion.CodeObjectV4,
            3 => HsacoCodeObjectVersion.CodeObjectV5,
            >= 4 => HsacoCodeObjectVersion.CodeObjectV6,
            _ => HsacoCodeObjectVersion.Unknown
        };

        uint eFlags = BinaryPrimitives.ReadUInt32LittleEndian(elf.Slice(48, 4));
        byte mach = (byte)(eFlags & 0xFF);
        arch = MapAmdGpuMachToArch(mach);
        warpSize = string.IsNullOrEmpty(arch) ? 32 : AmdRdnaEngine.ResolveWarpSizeFromArch(arch, arch);
        return true;
    }

    private static bool IsElfHeader(ReadOnlySpan<byte> data)
        => data.Length >= 4 &&
           data[0] == 0x7F &&
           data[1] == (byte)'E' &&
           data[2] == (byte)'L' &&
           data[3] == (byte)'F';

    private static string ExtractArchFromTriple(string triple)
    {
        int idx = triple.LastIndexOf("--", StringComparison.Ordinal);
        if (idx >= 0 && idx + 2 < triple.Length)
        {
            string tail = triple[(idx + 2)..];
            int colon = tail.IndexOf(':');
            return colon >= 0 ? tail[..colon] : tail;
        }
        return string.Empty;
    }

    private static string NormalizeArchToken(string arch)
    {
        string trimmed = arch.Trim();
        int colon = trimmed.IndexOf(':');
        if (colon >= 0) trimmed = trimmed[..colon];
        return trimmed.ToLowerInvariant();
    }

    private static bool MatchesArch(string entryArch, string normalizedTarget)
    {
        if (string.IsNullOrEmpty(entryArch))
            return false;

        return string.Equals(NormalizeArchToken(entryArch), normalizedTarget, StringComparison.OrdinalIgnoreCase);
    }

    private static string MapAmdGpuMachToArch(byte mach) => mach switch
    {
        0x3F => "gfx90a",
        0x41 => "gfx1100",
        0x42 => "gfx1101",
        0x43 => "gfx1150", // Note: AMDGPU EF_AMDGPU_MACH overlaps between llvm releases; triple is primary
        0x48 => "gfx1200",
        0x4C => "gfx942",
        0x4E => "gfx1201",
        0x4F => "gfx950",
        _ => string.Empty
    };

    private static ulong AlignUp(ulong value, ulong alignment)
        => (value + alignment - 1UL) & ~(alignment - 1UL);
}
