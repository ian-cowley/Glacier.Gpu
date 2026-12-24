# Glacier.Gpu Benchmarks

All measurements below come from physical hardware execution across our Windows 11, Fedora 45 Linux, and Apple Silicon M6 macOS test hosts. Synthetic bandwidth/VRAM model tables present inside `RealWorldBenchmarks` methods 1 and 3 are omitted here.

## Test Environments

- **Windows 11 Dual-GPU & XDNA 2 Workstation:** AMD Ryzen AI 9 HX 370 (12 cores / 24 threads, Zen 5, 31 GB RAM, Windows 11 `10.0.26300.0`), NVIDIA GeForce RTX 4060 Laptop GPU (8 GB GDDR6, Ada Lovelace `sm_89`), AMD Radeon 890M Graphics (16 CUs / 8 WGPs, RDNA 3.5 `gfx1150`, Wave32), AMD XDNA 2 NPU (`kipudrv.inf` `32.0.20102.4480` `aie2p`, XRT `2.21.0.8679`), `.NET 10.0.16` (`.NET SDK 11.0.101`, Release x64)
- **EVO-X1 Fedora 45 Linux Workstation:** AMD Ryzen AI 9 HX 370 (12 cores / 24 threads, Zen 5, 48 GB LPDDR5X, Fedora 45 Linux `7.3.8-300.fc45.x86_64`), AMD Radeon 890M Graphics (`gfx1150`, ROCm 7.2), AMD XDNA 2 NPU (`/dev/accel/accel0` `amdxdna` `0.10`, `8x6` AIE2P tiles, FW `1.1.2.64`, `1267 / 1800 MHz`, XRT `2.28.0.9187`), `.NET 10.0.15` (Release x64)
- **Apple Silicon M6 Mac Mini:** Apple M6 (12 CPU cores: 2 Super + 4 Performance + 6 Efficiency; 12 GPU cores, `MTLGPUFamilyApple11` Metal 4; 32 GiB UMA, `24.96 GiB` `recommendedMaxWorkingSetSize`), `macOS 27.3.0`, `.NET 10.0.16` (`.NET SDK 11.0.101`, Release `Arm64`)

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
| `cuLaunchKernel` baseline (`10,000` iters) | NVIDIA RTX 4060 Laptop | `10.495 us` (`95,280 launches/s`) |
| `PersistentRingBuffer.Enqueue` (`10,000` iters) | NVIDIA RTX 4060 Laptop | **1.118 us** (`894,150 tasks/s`, `9.4x` faster enqueue) |
| `MeasureRingBufferLatency` (`10,000` iters) | NVIDIA RTX 4060 Laptop | `9,480.347 us` round-trip batch (`verified=True`) |
| `NvidiaSassEngine.BenchmarkFmaCompute` (`4M` elems x `250`) | NVIDIA RTX 4060 Laptop | **13.63 TFLOPS** (`1.23 ms`) |
| `AmdRdnaEngine.BenchmarkUnifiedBandwidth` (`hipMemcpy` D2D `256 MB`) | AMD Radeon 890M (`gfx1150`, Wave32) | **36.80 GB/s** (`6.79 ms`) |
| `AmdRdnaEngine.TestZeroCopyDirectAccess` (HSACO `zero_copy_verify`) | AMD Radeon 890M (`gfx1150`, Wave32) | **23.40 us** (`verified=True`) |
| `AmdRdnaEngine.BenchmarkWaveGemv` (`1000x2048` HSACO `wave_gemv_f32`) | AMD Radeon 890M (`gfx1150`, Wave32) | **105.96 us** (**77.43 GB/s**, `verified=True`) |
| `AmdRdnaEngine.BenchmarkFmaCompute` (`1M` elems x `250` HSACO) | AMD Radeon 890M (`gfx1150`, Wave32) | **2.75 TFLOPS** (`1.52 ms`) |
| `D3D12ComputeEngine.MeasureCommandListDispatchLatency` (`200` iters) | AMD Radeon 890M | **7.71 us** dispatch / **76.18 us** round-trip (`verified=True`) |
| `HeterogeneousEngine.RunConcurrentWorkload` | RTX 4060 + Radeon 890M | **114.87 ms** total (`13.36 TFLOPS` NV + `39.65 GB/s` AMD DMA) |

## 2. CUDA Graph DAG Replay vs Direct Launch (Benchmark 4)

Workload: `16`-kernel `VectorAdd` chain (`N=4096`, `1,000` iterations, `RTX 4060 Laptop sm_89`):

| Execution Mode | Latency per 16-Kernel Batch | Notes |
| :--- | ---: | :--- |
| Direct stream `cuLaunchKernel` loop | `174.17 us` (`10.89 us/kernel`) | Standard driver submission |
| `CudaGraphExecutor.Replay` | **31.62 us** (`40 B` alloc) | **5.51x faster** (`142.55 us` saved/batch) |

## 3. Direct3D 12 Wave32 vs Wave64 GEMV on AMD Radeon 890M (Benchmark 2)

Workload: `1,000` rows x `2,048` columns FP32 GEMV (`50` iterations):

| Workgroup Wave Mode | Measured Pass Latency | Relative Speed |
| :--- | ---: | :---: |
| Wave64 (`[numthreads(64, 1, 1)]`) | `101.9 us` | Baseline |
| Wave32 (`[numthreads(32, 2, 1)]`) | **89.5 us** | **+12.2% faster (`1.14x`)** |

## 4. Vulkan 1.3 Persistent `HOST_CACHED` Staging Throughput (Benchmark 5)

| Vulkan Device & Driver | `dp4a` / `PreferStaging` | `16 MB` Upload / Download | `36 MB` Upload / Download |
| :--- | :---: | :--- | :--- |
| **NVIDIA RTX 4060 Laptop** (`1.4.357`, `7,956 MB` BAR) | `True` / `False` | `1.99 ms` (**7.83 GB/s**) / `1.97 ms` (**7.91 GB/s**) | `4.68 ms` (**7.51 GB/s**) / `4.63 ms` (**7.59 GB/s**) |
| **D3D12 (RTX 4060 Laptop)** (`1.2.359`, `0 MB` BAR) | `True` / `True` | `1.97 ms` (**7.94 GB/s**) / `1.92 ms` (**8.12 GB/s**) | `4.40 ms` (**7.99 GB/s**) / `4.49 ms` (**7.82 GB/s**) |
| **AMD Radeon 890M** (`1.4.359`, `10,936 MB` BAR) | `True` / `False` | `1.15 ms` (**13.65 GB/s**) / `1.27 ms` (**12.34 GB/s**) | `2.39 ms` (**14.73 GB/s**) / `2.37 ms` (**14.86 GB/s**) |
| **D3D12 (Radeon 890M)** (`1.2.359`, `15,892 MB` BAR) | `True` / `False` | `1.12 ms` (**13.93 GB/s**) / `1.09 ms` (**14.33 GB/s**) | `2.49 ms` (**14.15 GB/s**) / `2.36 ms` (**14.90 GB/s**) |

## 5. Vulkan 2 MiB `VulkanMegaArena`, BDA Zero-Descriptor Dispatch & Capability Probing (Benchmark 7)

Workload: `500` sequential `16 KB` alloc/free cycles (`vkAllocateMemory` vs `VulkanMegaArena`), and `4,096`-element `VectorAdd` dispatch (`Legacy DescriptorSet` vs `DispatchComputeBda` zero-descriptor push-constant vs `16`-kernel `VulkanCommandBatch`):

| Vulkan Physical Device | Capabilities Probed | `500x 16 KB` Alloc+Free (Legacy -> Arena) | Dispatch Latency & Managed Alloc (Legacy -> BDA Zero-Desc -> 16x Batch) |
| :--- | :--- | :--- | :--- |
| **NVIDIA RTX 4060 Laptop** | `Sg=32 [32..32], ReqSg32=True, BDA=True, CoopMat(F16=True, I8=False)` | `518.39 us` -> **0.070 us/buf** (**7,426.8x**) | `64.28 us (424 B)` -> **65.61 us (0 B, 0.98x)** -> **8.26 us/k (1 B/batch, 7.78x)** |
| **AMD Radeon 890M** | `Sg=64 [32..64], ReqSg32=True, BDA=True, CoopMat(F16=True, I8=True)` | `504.11 us` -> **0.087 us/buf** (**5,794.4x**) | `77.82 us (424 B)` -> **71.45 us (0 B, 1.09x)** -> **5.81 us/k (1 B/batch, 13.38x)** |

## 6. v2.1.0 Unified `GpuBuffer<T>` Transfers & `GpuBufferPool<T>` Reuse (Benchmark 8)

Workload: `16 MB` (`4,194,304` `float`s) `CopyFromHost` (`HtoD`), `CopyFromDevice` (`DtoD`), and `CopyToHost` (`DtoH`) across `10` iterations, plus `1,000` `GpuBufferPool<float>` `Rent` + `Return` cycles (`1,024` elements):

| Backend & Physical Device | `HtoD` (`16 MB`) | `DtoD` (`16 MB`) | `DtoH` (`16 MB`) | `GpuBufferPool` Rent+Return |
| :--- | ---: | ---: | ---: | ---: |
| **CUDA** (`RTX 4060 Laptop`) | `11.22 GB/s` (`1.39 ms`) | **248.77 GB/s** (`0.06 ms`) | `11.62 GB/s` (`1.34 ms`) | `69.9 ns` |
| **AMD HIP** (`Radeon 890M`, `gfx1150`) | `14.98 GB/s` (`1.04 ms`) | `28.11 GB/s` (`0.56 ms`) | **16.73 GB/s** (`0.93 ms`) | `68.6 ns` |
| **Vulkan** (`RTX 4060 Laptop`) | `10.27 GB/s` (`1.52 ms`) | `66.75 GB/s` (`0.23 ms`) | `8.31 GB/s` (`1.88 ms`) | `328.6 ns` |
| **Vulkan** (`Radeon 890M`) | **39.06 GB/s** (`0.40 ms`) | `25.70 GB/s` (`0.61 ms`) | `14.61 GB/s` (`1.07 ms`) | `152.4 ns` |
| **Direct3D 12** (`Radeon 890M`) | `6.34 GB/s` (`2.47 ms`) | `33.14 GB/s` (`0.47 ms`) | `5.77 GB/s` (`2.71 ms`) | **43.7 ns** |

---

## 7. DirectML Graph Delegate & Apple Silicon M6 Metal 4 Dispatch

### 7.1 Apple Silicon M6 Metal 4 UMA Bandwidth & Command Dispatch (`MTLGPUFamilyApple11`)

Measured in `Release` `Arm64` on **Apple M6 Mac Mini** (`macOS 27.3.0`, 12 GPU cores, 32 GiB UMA, `.NET 10.0.16`, `DOTNET_GCHeapHardLimit=0x180000000`):

| Operation / Mode | Workload & Scope | Median Latency | p95 Latency | Measured Throughput / Rate |
| :--- | :--- | ---: | ---: | ---: |
| `vector_add_fp32_uma` (`MetalComputeEngine`) | `64 MiB/vec` (`192 MiB` total), zero-copy `MTLStorageModeShared` (5/30 iters) | `1.5052 ms` | `1.5555 ms` | **133.75 GB/s** |
| `dispatch_latency_vector_add` (Unbatched) | `N=4,096`, `500` back-to-back commit+wait dispatches (1/5 batches) | `53.7793 ms` | `62.8211 ms` | **107.56 us/dispatch** |
| Batched Single-`MTLCommandBuffer` Dispatch | `200` compute dispatches encoded into one `MTLCommandBuffer` + single wait | `3.34 ms` | — | **16.7 us/dispatch** (`8.0x` vs `133.2 us` unbatched) |

*Note: `IMetalRuntime` mocks remain in `Glacier.Gpu.Tests` and `MetalAndDirectMlBenchmarks` so Windows and Linux CI runners verify managed MSL pipeline caching and buffer lifecycles without loading macOS frameworks.*

### 7.2 DirectML Graph Delegate (`BenchmarkDotNet v0.15.8 ShortRun`, Ryzen AI 9 HX 370 Win11)

Reproduce with `dotnet run --project benchmarks/Glacier.Gpu.Benchmarks/Glacier.Gpu.Benchmarks.csproj -c Release -- --job short --filter *MetalAndDirectMlBenchmarks*`:

| Method | Scope | Mean | StdDev | Allocated |
| :--- | :--- | ---: | ---: | ---: |
| `DirectMlGraphDelegate` Build+Compile | `GEMM + ElementWiseAdd + ReLU` | `679.0 ns` | `134.05 ns` | `2,352 B` |
| `DirectMlGraphDelegate` Execute Fallback | `64x128 * 128x64` (`GEMM + Add + ReLU`) | `435.202 us` | `11.862 us` | `50,128 B` |

---

## 8. AMD XDNA 2 NPU Hardware Probe & XRT Buffer Object Telemetry (`XdnaNpuDriver`)

Measured in `Release` x64 on **AMD Ryzen AI 9 HX 370 (AIE2P / XDNA 2)** across **Windows 11** (`xrt_coreutil.dll` XRT `2.21.0.8679`, driver `32.0.20102.4480` `aie2p`) and **EVO-X1 Fedora 45 Linux** (`libxrt_coreutil.so.2` XRT `2.28.0.9187` + direct `/dev/accel/accel0` `DRM_IOCTL_AMDXDNA_GET_INFO = 0xC0106447` ioctls on kernel `7.3.8-300.fc45.x86_64`):

| Operation (`XdnaNpuDriver`) | Host & Runtime | Scope / Hardware Telemetry | Median Latency | Throughput / Notes |
| :--- | :--- | :--- | ---: | :--- |
| `TryQueryLinuxAccelDevice("/dev/accel/accel0")` | Fedora 45 (`amdxdna` `0.10`) | 5 `DRM_IOCTL_AMDXDNA_GET_INFO` queries (`AIE 1.1`, **`8x6` AIE2P tiles**, FW `1.1.2.64`) | **47.40 us** | Active clocks **`1267 / 1800 MHz`** MP-NPU / H-Clock (`396 / 792 MHz` idle) |
| `XdnaNpuDriver.Probe(deviceIndex: 0)` | Win11 (`XRT 2.21.0.8679`) | `xrtVersion*` + `xrtDeviceOpen(0)` + `xrtDeviceClose` (50 iters) | **185.70 us** | `p95 = 363.50 us`; `IsDeviceAccessible = True` |
| `XdnaNpuDriver.Probe(deviceIndex: 0)` | Fedora 45 (`XRT 2.28.0.9187`) | `xrtVersion*` + `xrtDeviceOpen(0)` + `/dev/accel/accel0` ioctls (50 iters) | **10.66 ms** | `p95 = 14.27 ms`; combines XRT + `XdnaLinuxAccelInfo` |
| `BoAlloc` + `BoMap` + `BoFree` (`4 MiB`) | Win11 XRT `2.21` / Fedora 45 XRT `2.28` | `4,194,304 B` `XRT_BO_FLAGS_HOST_ONLY` lifecycle (25 cycles) | **167.50 us** / **634.20 us** | 64-bit `ulong` `xrtBufferFlags` (`1UL << 29`) |
| `BoWrite` + `BoSync(ToDevice)` (`4 MiB`) | Win11 XRT `2.21` / Fedora 45 XRT `2.28` | Host-pinned BO write + DMA sync to device (40 cycles) | **162.50 us** / **123.80 us** | **25.81 GB/s** (Win11) / **33.88 GB/s** (Fedora 45) |
| `BoSync(FromDevice)` + `BoRead` (`4 MiB`) | Win11 XRT `2.21` / Fedora 45 XRT `2.28` | DMA sync from device + host readback (40 cycles) | **163.50 us** / **124.80 us** | **25.65 GB/s** (Win11) / **33.61 GB/s** (Fedora 45) |

*Operational constraint: `XRT_BO_FLAGS_HOST_ONLY` allocates host-mapped staging BOs without an active hardware context, whereas device-backed BO flags (`XRT_BO_FLAGS_CACHEABLE` / `XRT_BO_FLAGS_NONE`) require loading an `.xclbin` (`DeviceLoadXclbinFile`) and passing a valid kernel memory-group index first.*
