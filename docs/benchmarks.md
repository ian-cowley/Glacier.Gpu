# Glacier.Gpu Benchmarks

All measurements below come from physical hardware execution on this workstation. Synthetic bandwidth/VRAM model tables present inside `RealWorldBenchmarks` methods 1 and 3 are omitted here.

## Test Environment

- **CPU:** AMD Ryzen AI 9 HX 370 (12 cores / 24 threads, Zen 5)
- **Discrete GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB GDDR6, Ada Lovelace `sm_89`)
- **Integrated GPU:** AMD Radeon 890M Graphics (16 CUs, RDNA 3.5 `gfx1150`)
- **RAM:** 31 GB
- **OS:** Windows 11 (`10.0.26300.0`)
- **Runtime:** `.NET 10.0.15` (`.NET SDK 11.0.100`, Release x64)

## Reproduce Locally

```bash
# Real-world hardware suite (Wave32 vs Wave64, CUDA Graphs, Vulkan staging, RingBuffer, SASS FMA, HIP DMA, D3D12, Dual-GPU)
dotnet run --project benchmarks/Glacier.Gpu.Benchmarks/Glacier.Gpu.Benchmarks.csproj -c Release

# BenchmarkDotNet dispatch microbenchmarks
dotnet run --project benchmarks/Glacier.Gpu.Benchmarks/Glacier.Gpu.Benchmarks.csproj -c Release -- --bdn
```

---

## 1. Bare-Metal Dispatch, Compute & Heterogeneous Overlap (Benchmark 6)

| Engine / Operation | Device | Measured Result |
| :--- | :--- | :--- |
| `cuLaunchKernel` baseline (`10,000` iters) | NVIDIA RTX 4060 Laptop | `10.442 us` (`95,763 launches/s`) |
| `PersistentRingBuffer.Enqueue` (`10,000` iters) | NVIDIA RTX 4060 Laptop | **1.336 us** (`748,553 tasks/s`, `7.8x` faster enqueue) |
| `MeasureRingBufferLatency` (`10,000` iters) | NVIDIA RTX 4060 Laptop | `9,632.888 us` round-trip batch (`verified=True`) |
| `NvidiaSassEngine.BenchmarkFmaCompute` (`4M` elems x `250`) | NVIDIA RTX 4060 Laptop | **13.72 TFLOPS** (`1.22 ms`) |
| `AmdRdnaEngine.BenchmarkUnifiedBandwidth` (`hipMemcpy` D2D `256 MB`) | AMD Radeon 890M | **28.96 GB/s** (`8.63 ms`) |
| `D3D12ComputeEngine.MeasureCommandListDispatchLatency` (`200` iters) | AMD Radeon 890M | **10.65 us** dispatch / **84.70 us** round-trip (`verified=True`) |
| `HeterogeneousEngine.RunConcurrentWorkload` | RTX 4060 + Radeon 890M | **126.81 ms** total (`13.34 TFLOPS` NV + `37.20 GB/s` AMD DMA) |

## 2. CUDA Graph DAG Replay vs Direct Launch (Benchmark 4)

Workload: `16`-kernel `VectorAdd` chain (`N=4096`, `1,000` iterations, `RTX 4060 Laptop sm_89`):

| Execution Mode | Latency per 16-Kernel Batch | Notes |
| :--- | ---: | :--- |
| Direct stream `cuLaunchKernel` loop | `162.30 us` (`10.14 us/kernel`) | Standard driver submission |
| `CudaGraphExecutor.Replay` | **28.75 us** (`40 B` alloc) | **5.64x faster** (`133.55 us` saved/batch) |

## 3. Direct3D 12 Wave32 vs Wave64 GEMV on AMD Radeon 890M (Benchmark 2)

Workload: `1,000` rows x `2,048` columns FP32 GEMV (`50` iterations):

| Workgroup Wave Mode | Measured Pass Latency | Relative Speed |
| :--- | ---: | :---: |
| Wave64 (`[numthreads(64, 1, 1)]`) | `92.0 us` | Baseline |
| Wave32 (`[numthreads(32, 2, 1)]`) | **84.1 us** | **+8.6% faster (`1.09x`)** |

## 4. Vulkan 1.3 Staging Throughput Across Detected Adapters (Benchmark 5)

| Vulkan Device & Driver | `dp4a` / `PreferStaging` | `16 MB` Upload / Download | `36 MB` Upload / Download |
| :--- | :---: | :--- | :--- |
| **NVIDIA RTX 4060 Laptop** (`1.4.357`, `7,956 MB` BAR) | `True` / `False` | `1.98 ms` (**7.89 GB/s**) / `121.24 ms` (`0.13 GB/s`) | `5.59 ms` (**6.29 GB/s**) / `264.86 ms` (`0.13 GB/s`) |
| **D3D12 (RTX 4060 Laptop)** (`1.2.359`, `0 MB` BAR) | `True` / `True` | `2.54 ms` (**6.15 GB/s**) / `117.17 ms` (`0.13 GB/s`) | `5.66 ms` (**6.21 GB/s**) / `267.33 ms` (`0.13 GB/s`) |
| **AMD Radeon 890M** (`1.4.359`, `10,936 MB` BAR) | `True` / `False` | `1.77 ms` (**8.83 GB/s**) / `121.84 ms` (`0.13 GB/s`) | `2.82 ms` (**12.46 GB/s**) / `264.56 ms` (`0.13 GB/s`) |
| **D3D12 (Radeon 890M)** (`1.2.359`, `15,892 MB` BAR) | `True` / `False` | `1.98 ms` (**7.89 GB/s**) / `118.48 ms` (`0.13 GB/s`) | `3.63 ms` (**9.68 GB/s**) / `264.68 ms` (`0.13 GB/s`) |
