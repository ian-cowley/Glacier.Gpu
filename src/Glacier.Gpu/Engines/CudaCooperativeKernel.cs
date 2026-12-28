// <copyright file="CudaCooperativeKernel.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

using System;
using Glacier.Gpu.Drivers;

namespace Glacier.Gpu.Engines;

/// <summary>
/// Describes validated occupancy and resident-grid limits for launching a cooperative
/// persistent megakernel via <c>cuLaunchCooperativeKernel</c> (grid-wide barrier sync).
/// </summary>
public readonly record struct CooperativeGridPlan(
    int SmCount,
    int MaxBlocksPerSm,
    int MaxResidentBlocks,
    uint GridDimX,
    uint GridDimY,
    uint GridDimZ,
    uint BlockDimX,
    uint BlockDimY,
    uint BlockDimZ,
    uint DynamicSharedMemBytes)
{
    /// <summary>Total number of thread blocks in the launch grid.</summary>
    public long TotalBlocks => (long)GridDimX * GridDimY * GridDimZ;
}

/// <summary>
/// Helper for launching multi-SM cooperative persistent megakernels (<c>cg::this_grid().sync()</c> /
/// GPU-scope barrier) with strict hardware occupancy validation so grids can never deadlock on oversubscription.
/// </summary>
public static unsafe class CudaCooperativeKernel
{
    /// <summary>
    /// Validates that a requested cooperative grid fits strictly within the device's resident block capacity
    /// (<c>1 &lt;= totalBlocks &lt;= smCount * maxBlocksPerSm</c>).
    /// </summary>
    public static CooperativeGridPlan ValidateCooperativeGrid(
        int smCount,
        int maxBlocksPerSm,
        uint gridDimX,
        uint gridDimY,
        uint gridDimZ,
        uint blockDimX,
        uint blockDimY,
        uint blockDimZ,
        uint dynamicSharedMemBytes = 0)
    {
        if (smCount <= 0)
            throw new ArgumentOutOfRangeException(nameof(smCount), smCount, "SM count must be positive.");
        if (maxBlocksPerSm <= 0)
            throw new ArgumentOutOfRangeException(nameof(maxBlocksPerSm), maxBlocksPerSm, "Max active blocks per SM must be positive.");
        if (gridDimX == 0 || gridDimY == 0 || gridDimZ == 0)
            throw new ArgumentOutOfRangeException(nameof(gridDimX), "Cooperative grid dimensions must all be >= 1.");
        if (blockDimX == 0 || blockDimY == 0 || blockDimZ == 0)
            throw new ArgumentOutOfRangeException(nameof(blockDimX), "Cooperative block dimensions must all be >= 1.");

        long maxResident = (long)smCount * maxBlocksPerSm;
        long totalBlocks = (long)gridDimX * gridDimY * gridDimZ;
        if (totalBlocks > maxResident)
        {
            throw new ArgumentOutOfRangeException(
                nameof(gridDimX),
                totalBlocks,
                $"Cooperative grid ({totalBlocks} blocks) exceeds resident device capacity ({maxResident} blocks = {smCount} SMs * {maxBlocksPerSm} blocks/SM). Launching would deadlock grid.sync().");
        }

        return new CooperativeGridPlan(
            SmCount: smCount,
            MaxBlocksPerSm: maxBlocksPerSm,
            MaxResidentBlocks: (int)maxResident,
            GridDimX: gridDimX,
            GridDimY: gridDimY,
            GridDimZ: gridDimZ,
            BlockDimX: blockDimX,
            BlockDimY: blockDimY,
            BlockDimZ: blockDimZ,
            DynamicSharedMemBytes: dynamicSharedMemBytes);
    }

    /// <summary>
    /// Queries hardware occupancy and computes the maximum safe resident 1D grid plan for a cooperative megakernel.
    /// </summary>
    public static CooperativeGridPlan CreateMaxResidentPlan(
        int device,
        IntPtr kernelFunc,
        uint blockDimX,
        uint dynamicSharedMemBytes = 0)
    {
        if (kernelFunc == IntPtr.Zero)
            throw new ArgumentException("Kernel function handle must be non-zero.", nameof(kernelFunc));

        CudaL2CacheInfo info = CuDriver.GetL2CacheInfo(device);
        if (!info.SupportsCooperativeLaunch)
            throw new PlatformNotSupportedException($"CUDA device {device} does not support cooperative kernel launches.");

        int smCount = CuDriver.GetMultiprocessorCount(device);
        int maxThreads = CuDriver.GetMaxThreadsPerBlock(device);
        if (blockDimX == 0 || blockDimX > (uint)maxThreads)
            throw new ArgumentOutOfRangeException(nameof(blockDimX), blockDimX, $"Block size must be in [1, {maxThreads}].");

        CuDriver.Check(
            CuDriver.OccupancyMaxActiveBlocksPerMultiprocessor(out int bps, kernelFunc, (int)blockDimX, dynamicSharedMemBytes),
            "cuOccupancyMaxActiveBlocksPerMultiprocessor");

        if (bps <= 0)
            throw new InvalidOperationException($"Kernel cannot fit even 1 active block per SM with blockDim={blockDimX} and sharedMem={dynamicSharedMemBytes} bytes.");

        uint gridX = (uint)checked(smCount * bps);
        return ValidateCooperativeGrid(smCount, bps, gridX, 1, 1, blockDimX, 1, 1, dynamicSharedMemBytes);
    }

    /// <summary>
    /// Validates occupancy limits and launches <paramref name="kernelFunc"/> cooperatively on <paramref name="hStream"/>.
    /// </summary>
    public static CooperativeGridPlan Launch(
        int device,
        IntPtr kernelFunc,
        uint gridDimX, uint gridDimY, uint gridDimZ,
        uint blockDimX, uint blockDimY, uint blockDimZ,
        uint dynamicSharedMemBytes,
        IntPtr hStream,
        IntPtr kernelParams)
    {
        if (kernelFunc == IntPtr.Zero)
            throw new ArgumentException("Kernel function handle must be non-zero.", nameof(kernelFunc));

        CudaL2CacheInfo info = CuDriver.GetL2CacheInfo(device);
        if (!info.SupportsCooperativeLaunch)
            throw new PlatformNotSupportedException($"CUDA device {device} does not support cooperative kernel launches.");

        int smCount = CuDriver.GetMultiprocessorCount(device);
        int blockSize = checked((int)((long)blockDimX * blockDimY * blockDimZ));
        CuDriver.Check(
            CuDriver.OccupancyMaxActiveBlocksPerMultiprocessor(out int bps, kernelFunc, blockSize, dynamicSharedMemBytes),
            "cuOccupancyMaxActiveBlocksPerMultiprocessor");

        CooperativeGridPlan plan = ValidateCooperativeGrid(
            smCount, bps, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, dynamicSharedMemBytes);

        CuDriver.Check(
            CuDriver.LaunchCooperativeKernel(
                kernelFunc,
                plan.GridDimX, plan.GridDimY, plan.GridDimZ,
                plan.BlockDimX, plan.BlockDimY, plan.BlockDimZ,
                plan.DynamicSharedMemBytes,
                hStream,
                kernelParams),
            "cuLaunchCooperativeKernel");

        return plan;
    }
}
