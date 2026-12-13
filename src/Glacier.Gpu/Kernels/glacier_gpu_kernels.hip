// <copyright file="glacier_gpu_kernels.hip" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

#include <hip/hip_runtime.h>
#include <stdint.h>

extern "C" __global__ void zero_copy_verify(
    const float* __restrict__ src,
    float* __restrict__ dst,
    uint32_t count,
    float scale,
    float bias)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < count)
    {
        dst[tid] = src[tid] * scale + bias;
    }
}

extern "C" __global__ void vector_add(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    uint32_t count)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < count)
    {
        c[tid] = a[tid] + b[tid];
    }
}

extern "C" __global__ void vector_fma_benchmark(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    uint32_t n,
    uint32_t loop_count)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n)
    {
        return;
    }

    float f0 = a[tid];
    float f1 = b[tid];
    float f2 = f0;
    float f3 = f1;
    float f4 = f0;
    float f5 = f1;
    float f6 = f0;
    float f7 = f1;
    float f8 = f0;
    float f9 = f1;
    const float scaleA = 1.00001f;
    const float scaleB = 0.99999f;

    for (uint32_t i = 0; i < loop_count; i++)
    {
        f2 = fmaf(f2, scaleA, f3);
        f4 = fmaf(f4, scaleB, f5);
        f6 = fmaf(f6, scaleA, f7);
        f8 = fmaf(f8, scaleB, f9);
        f3 = fmaf(f3, scaleA, f2);
        f5 = fmaf(f5, scaleB, f4);
        f7 = fmaf(f7, scaleA, f6);
        f9 = fmaf(f9, scaleB, f8);
    }

    c[tid] = (f2 + f3) + (f4 + f5) + (f6 + f7) + (f8 + f9);
}

// Wave32/Wave64-safe row-wise GEMV reduction (one workgroup of 64 threads per row).
// Uses __shfl_down with explicit wave width and shared memory cross-wave fold,
// remaining correct on both RDNA Wave32 (2 waves/block) and CDNA Wave64 (1 wave/block).
extern "C" __global__ void wave_gemv_f32(
    const float* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t cols)
{
    uint32_t row = blockIdx.x;
    if (row >= rows)
    {
        return;
    }

    uint32_t tid = threadIdx.x;
    uint32_t bdim = blockDim.x;
    const float* row_ptr = W + (size_t)row * cols;

    float sum = 0.0f;
    for (uint32_t i = tid; i < cols; i += bdim)
    {
        sum = fmaf(row_ptr[i], x[i], sum);
    }

    // Intra-wave shuffle reduction safe for both Wave32 and Wave64
    for (uint32_t offset = warpSize >> 1; offset > 0; offset >>= 1)
    {
        sum += __shfl_down(sum, offset);
    }

    __shared__ float s_wave_sums[32]; // Up to 1024 threads / 32 lanes = 32 waves max
    uint32_t lane = tid & (warpSize - 1);
    uint32_t wave_id = tid / warpSize;

    if (lane == 0)
    {
        s_wave_sums[wave_id] = sum;
    }
    __syncthreads();

    if (tid == 0)
    {
        uint32_t num_waves = (bdim + warpSize - 1) / warpSize;
        float total = 0.0f;
        for (uint32_t w = 0; w < num_waves; w++)
        {
            total += s_wave_sums[w];
        }
        y[row] = total;
    }
}
