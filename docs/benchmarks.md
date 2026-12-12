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
| `cuLaunchKernel` baseline (`10,000` iters) | NVIDIA RTX 4060 Laptop | `11.981 us` (`83,462 launches/s`) |
| `PersistentRingBuffer.Enqueue` (`10,000` iters) | NVIDIA RTX 4060 Laptop | **1.242 us** (`805,017 tasks/s`, `9.6x` faster enqueue) |
| `MeasureRingBufferLatency` (`10,000` iters) | NVIDIA RTX 4060 Laptop | `9,686.567 us` round-trip batch (`verified=True`) |
| `NvidiaSassEngine.BenchmarkFmaCompute` (`4M` elems x `250`) | NVIDIA RTX 4060 Laptop | **13.71 TFLOPS** (`1.22 ms`) |
| `AmdRdnaEngine.BenchmarkUnifiedBandwidth` (`hipMemcpy` D2D `256 MB`) | AMD Radeon 890M | **33.58 GB/s** (`7.45 ms`) |
| `D3D12ComputeEngine.MeasureCommandListDispatchLatency` (`200` iters) | AMD Radeon 890M | **7.48 us** dispatch / **76.40 us** round-trip (`verified=True`) |
| `HeterogeneousEngine.RunConcurrentWorkload` | RTX 4060 + Radeon 890M | **128.65 ms** total (`13.43 TFLOPS` NV + `36.58 GB/s` AMD DMA) |

## 2. CUDA Graph DAG Replay vs Direct Launch (Benchmark 4)

Workload: `16`-kernel `VectorAdd` chain (`N=4096`, `1,000` iterations, `RTX 4060 Laptop sm_89`):

| Execution Mode | Latency per 16-Kernel Batch | Notes |
| :--- | ---: | :--- |
| Direct stream `cuLaunchKernel` loop | `173.24 us` (`10.83 us/kernel`) | Standard driver submission |
| `CudaGraphExecutor.Replay` | **32.71 us** (`40 B` alloc) | **5.30x faster** (`140.54 us` saved/batch) |

## 3. Direct3D 12 Wave32 vs Wave64 GEMV on AMD Radeon 890M (Benchmark 2)

Workload: `1,000` rows x `2,048` columns FP32 GEMV (`50` iterations):

| Workgroup Wave Mode | Measured Pass Latency | Relative Speed |
| :--- | ---: | :---: |
| Wave64 (`[numthreads(64, 1, 1)]`) | `110.1 us` | Baseline |
| Wave32 (`[numthreads(32, 2, 1)]`) | **96.9 us** | **+12.0% faster (`1.14x`)** |

## 4. Vulkan 1.3 Persistent `HOST_CACHED` Staging Throughput (Benchmark 5)

| Vulkan Device & Driver | `dp4a` / `PreferStaging` | `16 MB` Upload / Download | `36 MB` Upload / Download |
| :--- | :---: | :--- | :--- |
| **NVIDIA RTX 4060 Laptop** (`1.4.357`, `7,956 MB` BAR) | `True` / `False` | `1.86 ms` (**8.40 GB/s**) / `2.12 ms` (**7.36 GB/s**) | `4.15 ms` (**8.47 GB/s**) / `4.24 ms` (**8.30 GB/s**) |
| **D3D12 (RTX 4060 Laptop)** (`1.2.359`, `0 MB` BAR) | `True` / `True` | `1.97 ms` (**7.92 GB/s**) / `2.12 ms` (**7.36 GB/s**) | `4.45 ms` (**7.91 GB/s**) / `4.67 ms` (**7.53 GB/s**) |
| **AMD Radeon 890M** (`1.4.359`, `10,936 MB` BAR) | `True` / `False` | `1.19 ms` (**13.15 GB/s**) / `1.24 ms` (**12.58 GB/s**) | `2.73 ms` (**12.89 GB/s**) / `2.64 ms` (**13.33 GB/s**) |
| **D3D12 (Radeon 890M)** (`1.2.359`, `15,892 MB` BAR) | `True` / `False` | `1.37 ms` (**11.42 GB/s**) / `1.16 ms` (**13.49 GB/s**) | `2.31 ms` (**15.19 GB/s**) / `2.34 ms` (**15.03 GB/s**) |

## 5. Vulkan 2 MiB `VulkanMegaArena`, BDA Zero-Descriptor Dispatch & Capability Probing (Benchmark 7)

Workload: `500` sequential `16 KB` alloc/free cycles (`vkAllocateMemory` vs `VulkanMegaArena`), and `4,096`-element `VectorAdd` dispatch (`Legacy DescriptorSet` vs `DispatchComputeBda` zero-descriptor push-constant vs `16`-kernel `VulkanCommandBatch`):

| Vulkan Physical Device | Capabilities Probed | `500x 16 KB` Alloc+Free (Legacy -> Arena) | Dispatch Latency & Managed Alloc (Legacy -> BDA Zero-Desc -> 16x Batch) |
| :--- | :--- | :--- | :--- |
| **NVIDIA RTX 4060 Laptop** | `Sg=32 [32..32], ReqSg32=True, BDA=True, CoopMat(F16=True, I8=False)` | `801.96 us` -> **0.102 us/buf** (**7,893.3x**) | `287.47 us (424 B)` -> **87.89 us (0 B, 3.27x)** -> **11.21 us/k (1 B/batch, 25.65x)** |
| **AMD Radeon 890M** | `Sg=64 [32..64], ReqSg32=True, BDA=True, CoopMat(F16=True, I8=True)` | `587.60 us` -> **0.090 us/buf** (**6,514.4x**) | `75.75 us (424 B)` -> **73.07 us (0 B, 1.04x)** -> **6.75 us/k (1 B/batch, 11.22x)** |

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
