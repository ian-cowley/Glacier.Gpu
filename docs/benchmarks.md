# Glacier.Gpu Benchmarks

All measurements below come from physical hardware execution on this workstation. Synthetic bandwidth/VRAM model tables present inside `RealWorldBenchmarks` methods 1 and 3 are omitted here.

## Test Environment

- **CPU:** AMD Ryzen AI 9 HX 370 (12 cores / 24 threads, Zen 5)
- **Discrete GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB GDDR6, Ada Lovelace `sm_89`)
- **Integrated GPU:** AMD Radeon 890M Graphics (16 CUs / 8 WGPs, RDNA 3.5 `gfx1150`, Wave32)
- **RAM:** 31 GB
- **OS:** Windows 11 (`10.0.26300.0`)
- **Runtime:** `.NET 10.0.16` (`.NET SDK 11.0.101`, Release x64)

## Reproduce Locally

```bash
# Real-world hardware suite (Wave32 vs Wave64, CUDA Graphs, Vulkan staging, RingBuffer, SASS FMA, HIP HSACO, D3D12, Dual-GPU)
dotnet run --project benchmarks/Glacier.Gpu.Benchmarks/Glacier.Gpu.Benchmarks.csproj -c Release

# BenchmarkDotNet dispatch microbenchmarks
dotnet run --project benchmarks/Glacier.Gpu.Benchmarks/Glacier.Gpu.Benchmarks.csproj -c Release -- --bdn
```

---

## 1. Bare-Metal Dispatch, Compute & Heterogeneous Overlap (Benchmark 6)

| Engine / Operation | Device | Measured Result |
| :--- | :--- | :--- |
| `cuLaunchKernel` baseline (`10,000` iters) | NVIDIA RTX 4060 Laptop | `11.223 us` (`89,102 launches/s`) |
| `PersistentRingBuffer.Enqueue` (`10,000` iters) | NVIDIA RTX 4060 Laptop | **1.628 us** (`614,104 tasks/s`, `6.9x` faster enqueue) |
| `MeasureRingBufferLatency` (`10,000` iters) | NVIDIA RTX 4060 Laptop | `9,586.809 us` round-trip batch (`verified=True`) |
| `NvidiaSassEngine.BenchmarkFmaCompute` (`4M` elems x `250`) | NVIDIA RTX 4060 Laptop | **13.62 TFLOPS** (`1.23 ms`) |
| `AmdRdnaEngine.BenchmarkUnifiedBandwidth` (`hipMemcpy` D2D `256 MB`) | AMD Radeon 890M (`gfx1150`, Wave32) | **32.23 GB/s** (`7.76 ms`) |
| `AmdRdnaEngine.TestZeroCopyDirectAccess` (HSACO `zero_copy_verify`) | AMD Radeon 890M (`gfx1150`, Wave32) | **71.70 us** (`verified=True`) |
| `AmdRdnaEngine.BenchmarkWaveGemv` (`1000x2048` HSACO `wave_gemv_f32`) | AMD Radeon 890M (`gfx1150`, Wave32) | **123.66 us** (**66.34 GB/s**, `verified=True`) |
| `AmdRdnaEngine.BenchmarkFmaCompute` (`1M` elems x `250` HSACO) | AMD Radeon 890M (`gfx1150`, Wave32) | **2.47 TFLOPS** (`1.70 ms`) |
| `D3D12ComputeEngine.MeasureCommandListDispatchLatency` (`200` iters) | AMD Radeon 890M | **14.46 us** dispatch / **88.49 us** round-trip (`verified=True`) |
| `HeterogeneousEngine.RunConcurrentWorkload` | RTX 4060 + Radeon 890M | **112.74 ms** total (`13.32 TFLOPS` NV + `35.51 GB/s` AMD DMA) |

## 2. CUDA Graph DAG Replay vs Direct Launch (Benchmark 4)

Workload: `16`-kernel `VectorAdd` chain (`N=4096`, `1,000` iterations, `RTX 4060 Laptop sm_89`):

| Execution Mode | Latency per 16-Kernel Batch | Notes |
| :--- | ---: | :--- |
| Direct stream `cuLaunchKernel` loop | `160.40 us` (`10.02 us/kernel`) | Standard driver submission |
| `CudaGraphExecutor.Replay` | **30.05 us** (`40 B` alloc) | **5.34x faster** (`130.35 us` saved/batch) |

## 3. Direct3D 12 Wave32 vs Wave64 GEMV on AMD Radeon 890M (Benchmark 2)

Workload: `1,000` rows x `2,048` columns FP32 GEMV (`50` iterations):

| Workgroup Wave Mode | Measured Pass Latency | Relative Speed |
| :--- | ---: | :---: |
| Wave64 (`[numthreads(64, 1, 1)]`) | `102.3 us` | Baseline |
| Wave32 (`[numthreads(32, 2, 1)]`) | **94.9 us** | **+7.3% faster (`1.08x`)** |

## 4. Vulkan 1.3 Persistent `HOST_CACHED` Staging Throughput (Benchmark 5)

| Vulkan Device & Driver | `dp4a` / `PreferStaging` | `16 MB` Upload / Download | `36 MB` Upload / Download |
| :--- | :---: | :--- | :--- |
| **NVIDIA RTX 4060 Laptop** (`1.4.357`, `7,956 MB` BAR) | `True` / `False` | `1.90 ms` (**8.23 GB/s**) / `1.89 ms` (**8.26 GB/s**) | `4.30 ms` (**8.18 GB/s**) / `4.30 ms` (**8.17 GB/s**) |
| **D3D12 (RTX 4060 Laptop)** (`1.2.359`, `0 MB` BAR) | `True` / `True` | `2.02 ms` (**7.72 GB/s**) / `2.35 ms` (**6.64 GB/s**) | `4.48 ms` (**7.85 GB/s**) / `4.67 ms` (**7.52 GB/s**) |
| **AMD Radeon 890M** (`1.4.359`, `10,936 MB` BAR) | `True` / `False` | `1.10 ms` (**14.24 GB/s**) / `1.05 ms` (**14.84 GB/s**) | `2.42 ms` (**14.52 GB/s**) / `2.38 ms` (**14.80 GB/s**) |
| **D3D12 (Radeon 890M)** (`1.2.359`, `15,892 MB` BAR) | `True` / `False` | `1.41 ms` (**11.10 GB/s**) / `1.36 ms` (**11.52 GB/s**) | `2.75 ms` (**12.76 GB/s**) / `2.46 ms` (**14.30 GB/s**) |

## 5. Vulkan 2 MiB `VulkanMegaArena`, BDA Zero-Descriptor Dispatch & Capability Probing (Benchmark 7)

Workload: `500` sequential `16 KB` alloc/free cycles (`vkAllocateMemory` vs `VulkanMegaArena`), and `4,096`-element `VectorAdd` dispatch (`Legacy DescriptorSet` vs `DispatchComputeBda` zero-descriptor push-constant vs `16`-kernel `VulkanCommandBatch`):

| Vulkan Physical Device | Capabilities Probed | `500x 16 KB` Alloc+Free (Legacy -> Arena) | Dispatch Latency & Managed Alloc (Legacy -> BDA Zero-Desc -> 16x Batch) |
| :--- | :--- | :--- | :--- |
| **NVIDIA RTX 4060 Laptop** | `Sg=32 [32..32], ReqSg32=True, BDA=True, CoopMat(F16=True, I8=False)` | `653.14 us` -> **0.070 us/buf** (**9,330.5x**) | `83.08 us (424 B)` -> **82.85 us (0 B, 1.00x)** -> **9.64 us/k (1 B/batch, 8.62x)** |
| **AMD Radeon 890M** | `Sg=64 [32..64], ReqSg32=True, BDA=True, CoopMat(F16=True, I8=True)` | `600.81 us` -> **0.088 us/buf** (**6,796.5x**) | `87.74 us (424 B)` -> **88.78 us (0 B, 0.99x)** -> **7.15 us/k (1 B/batch, 12.28x)** |

---

## 6. DirectML Graph Delegate & Metal Dispatch (`BenchmarkDotNet v0.15.8 ShortRun`)

> [!NOTE]
> The Apple Silicon Metal backend is **experimental — not yet run on Apple hardware**. Metal numbers below use `mock runtime — measures managed dispatch overhead only, not GPU performance`.

Reproduce with `dotnet run --project benchmarks/Glacier.Gpu.Benchmarks/Glacier.Gpu.Benchmarks.csproj -c Release -- --job short --filter *MetalAndDirectMlBenchmarks*`:

| Method | Scope | Mean | StdDev | Allocated |
| :--- | :--- | ---: | ---: | ---: |
| `DirectMlGraphDelegate` Build+Compile | `GEMM + ElementWiseAdd + ReLU` | `679.0 ns` | `134.05 ns` | `2,352 B` |
| `DirectMlGraphDelegate` Execute Fallback | `64x128 * 128x64` (`GEMM + Add + ReLU`) | `435.202 us` | `11.862 us` | `50,128 B` |
| `MetalComputeEngine` `DispatchVectorAdd` | `mock runtime — measures managed dispatch overhead only, not GPU performance` (`4,096` floats) | `258.1 ns` | `4.06 ns` | `80 B` |
| `MetalComputeEngine` `DispatchGemm` | `mock runtime — measures managed dispatch overhead only, not GPU performance` (`32x32`) | `852.9 ns` | `4.91 ns` | `80 B` |

### Validate on a Mac

1. Run `dotnet test Glacier.Gpu.slnx -c Release` on an `osx-arm64` Apple Silicon host.
2. Compile the built-in MSL shaders (`MetalKernelSources`) with `xcrun -sdk macosx metal` to confirm clean Air/metallib output.
3. Replace the mock runtime rows above with real Apple Silicon (M6) hardware measurements.
