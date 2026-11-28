# Glacier.Gpu Architecture

## 1. Subsystem Overview

```text
Glacier.Gpu
├── Factory/       GpuEngineFactory capability probes and adapter selection
├── Common/        IGpuEngine, GpuDeviceInfo, GpuBuffer<T>, UnifiedMemoryBlock<T>
├── Drivers/       Native AOT bindings: CuDriver, HipDriver, VulkanDriver, DirectMlDriver, NativeDriverResolver
├── Compilation/   KernelCompiler (ptxas / PTX JIT), KernelCache, KernelSources, GlacierComputeBridge
├── RingBuffer/    PersistentRingBuffer (Vyukov sequence turn lease) and 64-byte GpuWorkTask
└── Engines/       NvidiaSassEngine, CudaGraphExecutor, AmdRdnaEngine, D3D12ComputeEngine,
                   DirectMlEngine, VulkanContext/VulkanEngine, HeterogeneousEngine
```

---

## 2. Direct Driver Bindings & Constraints

1. **Zero C++ SDK Redistributables:** `CuDriver` (`nvcuda.dll` / `libcuda.so.1`), `HipDriver` (`amdhip64.dll`), and `VulkanDriver` bind directly to installed display drivers without requiring `cudart64.dll` or `hiprtc`.
2. **Windows Isolation:** `D3D12ComputeEngine` isolates `Vortice.Direct3D12` / `DXGI` calls behind `[SupportedOSPlatform("windows")]` and `[MethodImpl(MethodImplOptions.NoInlining)]` boundaries so the assembly loads safely on Linux without triggering missing-DLL errors at JIT/AOT load time.
3. **Honest Engine Boundaries:**
   - `AmdRdnaEngine` exposes HIP unified memory (`hipHostMalloc`) and `hipMemcpy` DMA diagnostics only (`TestZeroCopyDirectAccess()` throws `NotSupportedException`).
   - `D3D12ComputeEngine` executes via WDDM command lists (`GetOrCreateRingBuffer` throws `NotSupportedException`, and `DeviceInfo.SupportsPersistentRingBuffer` is `false`).

---

## 3. Persistent Ring Buffer & Cacheline Isolation (`PersistentRingBuffer`)

`PersistentRingBuffer` exchanges 64-byte `GpuWorkTask` descriptors mapped into both host virtual memory and GPU address space (`CU_MEMHOSTALLOC_DEVICEMAP`):

- **Task Descriptor (`GpuWorkTask`):** Exact 64-byte layout containing `TaskId`, `OpCode`, `ElementCount`, `Status`, `BufferA..D`, `Scalar`, `Flags`, and reserved padding.
- **MPMC Turn Lease:** Multi-threaded CPU producers reserve sequence IDs atomically via `Interlocked.Increment`, wait for `_slotSequences[slot]` (`CacheLineStride = 8` longs = 64 bytes per slot to avoid false sharing), issue `Sse.StoreFence()`, and publish `Status = 0` / `TaskId`.
- **GPU Consumer:** The persistent CUDA worker polls host-mapped slots via acquire loads (`ld.acquire.sys.global`), broadcasts task parameters across the CTA, runs the warp loop, and publishes completion (`st.release.sys.global`).

---

## 4. CUDA Graph Replay & Vulkan Staging Heuristics

### `CudaGraphExecutor`

Captures repeating kernel chains on non-blocking CUDA streams using `cuStreamBeginCapture_v2` / `cuGraphInstantiate` and replays them through a single `cuGraphLaunch` (`28.75 us` vs `162.30 us` for a 16-kernel chain on RTX 4060 Laptop). Multi-stream fork/join patterns synchronize via `ForkStream` and `JoinStream` events, and capture failures fall back to direct stream execution.

### `VulkanContext` Memory Topology Selection

`VulkanContext` inspects `VkPhysicalDeviceMemoryProperties`, `VK_KHR_shader_integer_dot_product` (`dp4a`), and `VK_KHR_cooperative_matrix`:

- When `MaxDeviceLocalHeapBytes > 2 * MaxHostVisibleDeviceLocalHeapBytes` (such as discrete GPUs behind a 256 MB BAR or D3D12-wrapped adapters reporting `0 MB` host-visible `DEVICE_LOCAL`), `PreferDeviceLocalStaging` becomes `true` and weight uploads copy through a reusable staging buffer (clamped between `DefaultMinStagingBytes = 4 MB` and `DefaultMaxStagingBytes = 32 MB`) via `vkCmdCopyBuffer`.
- On unified-memory APUs where host-visible VRAM equals total VRAM, buffers map directly without staging copies (`PreferDeviceLocalStaging = false`).
