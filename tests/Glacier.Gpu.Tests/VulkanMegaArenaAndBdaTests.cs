using System;
using System.Runtime.InteropServices;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;
using Xunit;
using Xunit.Abstractions;

namespace Glacier.Gpu.Tests;

public unsafe class VulkanMegaArenaAndBdaTests(ITestOutputHelper output)
{
    [StructLayout(LayoutKind.Sequential)]
    private struct VectorAddPushConstants
    {
        public ulong AddrA;
        public ulong AddrB;
        public ulong AddrC;
        public uint Count;
    }

    // Minimal SPIR-V 1.5 PhysicalStorageBuffer64 compute shader:
    //   layout(local_size_x = 64) in;
    //   layout(buffer_reference, std430) buffer F32Buf { float d[]; };
    //   layout(push_constant) uniform PC { uint64_t addrA; uint64_t addrB; uint64_t addrC; uint n; } pc;
    //   void main() { uint gid = gl_GlobalInvocationID.x; if (gid >= pc.n) return; F32Buf(pc.addrC).d[gid] = F32Buf(pc.addrA).d[gid] + F32Buf(pc.addrB).d[gid]; }
    private static readonly uint[] VectorAddBdaSpirv =
    [
        // Header (SPIR-V 1.5, bound = 48)
        0x07230203u, 0x00010500u, 0x00000000u, 48u, 0x00000000u,
        // OpCapability Shader(1), PhysicalStorageBufferAddresses(5347), Int64(11)
        (2u << 16) | 17u, 1u,
        (2u << 16) | 17u, 5347u,
        (2u << 16) | 17u, 11u,
        // OpMemoryModel PhysicalStorageBuffer64(5348) GLSL450(1)
        (3u << 16) | 14u, 5348u, 1u,
        // OpEntryPoint GLCompute(5) %1 "main" %2 %3
        (7u << 16) | 15u, 5u, 1u, 0x6E69616Du, 0x00000000u, 2u, 3u,
        // OpExecutionMode %1 LocalSize(17) 64 1 1
        (6u << 16) | 16u, 1u, 17u, 64u, 1u, 1u,
        // Decorations
        (4u << 16) | 71u, 2u, 11u, 28u,        // OpDecorate %2 BuiltIn GlobalInvocationId
        (3u << 16) | 71u, 4u, 2u,              // OpDecorate %4 Block
        (5u << 16) | 72u, 4u, 0u, 35u, 0u,     // OpMemberDecorate %4 0 Offset 0
        (5u << 16) | 72u, 4u, 1u, 35u, 8u,     // OpMemberDecorate %4 1 Offset 8
        (5u << 16) | 72u, 4u, 2u, 35u, 16u,    // OpMemberDecorate %4 2 Offset 16
        (5u << 16) | 72u, 4u, 3u, 35u, 24u,    // OpMemberDecorate %4 3 Offset 24
        (4u << 16) | 71u, 11u, 6u, 4u,         // OpDecorate %11 ArrayStride 4
        (3u << 16) | 71u, 12u, 2u,             // OpDecorate %12 Block
        (5u << 16) | 72u, 12u, 0u, 35u, 0u,    // OpMemberDecorate %12 0 Offset 0
        // Types & constants
        (2u << 16) | 19u, 5u,                  // %5 = OpTypeVoid
        (3u << 16) | 33u, 6u, 5u,              // %6 = OpTypeFunction %5
        (4u << 16) | 21u, 7u, 32u, 0u,         // %7 = OpTypeInt 32 0
        (4u << 16) | 21u, 8u, 64u, 0u,         // %8 = OpTypeInt 64 0
        (3u << 16) | 22u, 9u, 32u,             // %9 = OpTypeFloat 32
        (4u << 16) | 23u, 10u, 7u, 3u,         // %10 = OpTypeVector %7 3
        (3u << 16) | 29u, 11u, 9u,             // %11 = OpTypeRuntimeArray %9
        (3u << 16) | 30u, 12u, 11u,            // %12 = OpTypeStruct %11
        (4u << 16) | 32u, 13u, 5349u, 12u,     // %13 = OpTypePointer PhysicalStorageBuffer %12
        (4u << 16) | 32u, 14u, 5349u, 9u,      // %14 = OpTypePointer PhysicalStorageBuffer %9
        (6u << 16) | 30u, 4u, 8u, 8u, 8u, 7u,  // %4 = OpTypeStruct %8 %8 %8 %7
        (4u << 16) | 32u, 15u, 9u, 4u,         // %15 = OpTypePointer PushConstant %4
        (4u << 16) | 32u, 16u, 9u, 8u,         // %16 = OpTypePointer PushConstant %8
        (4u << 16) | 32u, 17u, 9u, 7u,         // %17 = OpTypePointer PushConstant %7
        (4u << 16) | 32u, 18u, 1u, 10u,        // %18 = OpTypePointer Input %10
        (4u << 16) | 32u, 19u, 1u, 7u,         // %19 = OpTypePointer Input %7
        (2u << 16) | 20u, 20u,                 // %20 = OpTypeBool
        (4u << 16) | 43u, 7u, 21u, 0u,         // %21 = OpConstant %7 0
        (4u << 16) | 43u, 7u, 22u, 1u,         // %22 = OpConstant %7 1
        (4u << 16) | 43u, 7u, 23u, 2u,         // %23 = OpConstant %7 2
        (4u << 16) | 43u, 7u, 24u, 3u,         // %24 = OpConstant %7 3
        // Global variables
        (4u << 16) | 59u, 18u, 2u, 1u,         // %2 = OpVariable %18 Input
        (4u << 16) | 59u, 15u, 3u, 9u,         // %3 = OpVariable %15 PushConstant
        // Function main (%1)
        (5u << 16) | 54u, 5u, 1u, 0u, 6u,      // OpFunction %5 None %6
        (2u << 16) | 248u, 25u,                // %25 = OpLabel
        (5u << 16) | 65u, 19u, 26u, 2u, 21u,   // %26 = OpAccessChain %19 %2 %21
        (4u << 16) | 61u, 7u, 27u, 26u,        // %27 = OpLoad %7 %26 (gid)
        (5u << 16) | 65u, 17u, 28u, 3u, 24u,   // %28 = OpAccessChain %17 %3 %24
        (4u << 16) | 61u, 7u, 29u, 28u,        // %29 = OpLoad %7 %28 (n)
        (5u << 16) | 172u, 20u, 30u, 27u, 29u, // %30 = OpUGreaterThanEqual %20 %27 %29
        (3u << 16) | 247u, 31u, 0u,            // OpSelectionMerge %31 None
        (4u << 16) | 250u, 30u, 32u, 31u,      // OpBranchConditional %30 %32 %31
        (2u << 16) | 248u, 32u,                // %32 = OpLabel
        (1u << 16) | 253u,                     // OpReturn
        (2u << 16) | 248u, 31u,                // %31 = OpLabel
        (5u << 16) | 65u, 16u, 33u, 3u, 21u,   // %33 = OpAccessChain %16 %3 %21
        (4u << 16) | 61u, 8u, 34u, 33u,        // %34 = OpLoad %8 %33 (addrA)
        (4u << 16) | 120u, 13u, 35u, 34u,      // %35 = OpConvertUToPtr %13 %34
        (6u << 16) | 65u, 14u, 36u, 35u, 21u, 27u, // %36 = OpAccessChain %14 %35 %21 %27
        (6u << 16) | 61u, 9u, 37u, 36u, 2u, 4u,    // %37 = OpLoad %9 %36 Aligned 4
        (5u << 16) | 65u, 16u, 38u, 3u, 22u,   // %38 = OpAccessChain %16 %3 %22
        (4u << 16) | 61u, 8u, 39u, 38u,        // %39 = OpLoad %8 %38 (addrB)
        (4u << 16) | 120u, 13u, 40u, 39u,      // %40 = OpConvertUToPtr %13 %39
        (6u << 16) | 65u, 14u, 41u, 40u, 21u, 27u, // %41 = OpAccessChain %14 %40 %21 %27
        (6u << 16) | 61u, 9u, 42u, 41u, 2u, 4u,    // %42 = OpLoad %9 %41 Aligned 4
        (5u << 16) | 129u, 9u, 43u, 37u, 42u,  // %43 = OpFAdd %9 %37 %42
        (5u << 16) | 65u, 16u, 44u, 3u, 23u,   // %44 = OpAccessChain %16 %3 %23
        (4u << 16) | 61u, 8u, 45u, 44u,        // %45 = OpLoad %8 %44 (addrC)
        (4u << 16) | 120u, 13u, 46u, 45u,      // %46 = OpConvertUToPtr %13 %45
        (6u << 16) | 65u, 14u, 47u, 46u, 21u, 27u, // %47 = OpAccessChain %14 %46 %21 %27
        (5u << 16) | 62u, 47u, 43u, 2u, 4u,    // OpStore %47 %43 Aligned 4
        (1u << 16) | 253u,                     // OpReturn
        (1u << 16) | 56u                       // OpFunctionEnd
    ];

    [Fact]
    public void VulkanDriver_AbiStructsAndConstants_MatchVulkanSpecification()
    {
        // VkPhysicalDeviceLimits is 504 bytes and VkPhysicalDeviceProperties is 824 bytes in Vulkan C ABI.
        Assert.Equal(504, sizeof(VulkanDriver.VkPhysicalDeviceLimits));
        Assert.Equal(824, sizeof(VulkanDriver.VkPhysicalDeviceProperties));
        Assert.Equal(IntPtr.Size == 8 ? 840 : 832, sizeof(VulkanDriver.VkPhysicalDeviceProperties2));
        Assert.Equal(IntPtr.Size == 8 ? 32 : 24, sizeof(VulkanDriver.VkPhysicalDeviceSubgroupProperties));
        Assert.Equal(IntPtr.Size == 8 ? 32 : 24, sizeof(VulkanDriver.VkPhysicalDeviceSubgroupSizeControlProperties));
        Assert.Equal(IntPtr.Size == 8 ? 24 : 16, sizeof(VulkanDriver.VkPhysicalDeviceSubgroupSizeControlFeatures));
        Assert.Equal(IntPtr.Size == 8 ? 24 : 12, sizeof(VulkanDriver.VkPipelineShaderStageRequiredSubgroupSizeCreateInfo));
        Assert.Equal(IntPtr.Size == 8 ? 32 : 20, sizeof(VulkanDriver.VkPhysicalDeviceBufferDeviceAddressFeatures));
        Assert.Equal(IntPtr.Size == 8 ? 24 : 16, sizeof(VulkanDriver.VkMemoryAllocateFlagsInfo));
        Assert.Equal(IntPtr.Size == 8 ? 24 : 12, sizeof(VulkanDriver.VkBufferDeviceAddressInfo));
        Assert.Equal(IntPtr.Size == 8 ? 56 : 52, sizeof(VulkanDriver.VkCooperativeMatrixPropertiesKHR));
        Assert.Equal(32, sizeof(VectorAddPushConstants));
    }

    [Fact]
    public void VulkanBufferSlice_DefaultAndProperties_AreCpuSafe()
    {
        VulkanBufferSlice empty = default;
        Assert.False(empty.IsValid);
        Assert.False(empty.HasDeviceAddress);
        Assert.False(empty.IsPersistentlyMapped);
        Assert.Throws<InvalidOperationException>(() => empty.AsSpan<float>());
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void VulkanContext_ProbesWave32SubgroupCoopMatrixAndBdaCapabilities()
    {
        if (!VulkanDriver.IsAvailable() || !VulkanContext.IsSupported) return;

        var devices = VulkanContext.EnumerateDevices();
        Assert.NotEmpty(devices);

        int hwCount = 0;
        foreach (var dev in devices)
        {
            if (dev.DeviceType == VulkanDriver.VK_PHYSICAL_DEVICE_TYPE_CPU) continue;
            hwCount++;

            using var engine = new VulkanEngine(dev.Ordinal);
            engine.Initialize();
            var ctx = engine.Context;

            Assert.True(ctx.SubgroupSize >= 1 && ctx.SubgroupSize <= 128);
            Assert.True(ctx.MinSubgroupSize <= ctx.SubgroupSize);
            Assert.True(ctx.MaxSubgroupSize >= ctx.SubgroupSize);
            Assert.True(ctx.MaxPushConstantsSize >= 128);
            Assert.Equal(ctx.SupportsBufferDeviceAddress, engine.SupportsBufferDeviceAddress);
            Assert.Equal(ctx.SupportsRequiredSubgroupSize32, engine.SupportsRequiredSubgroupSize32);
            Assert.Equal(ctx.HasCooperativeMatrixF16, engine.HasCooperativeMatrixF16);
            Assert.Equal(ctx.HasCooperativeMatrixI8, engine.HasCooperativeMatrixI8);

            output.WriteLine(
                $"[{dev.Ordinal}] {ctx.DeviceName} | Sg={ctx.SubgroupSize} [{ctx.MinSubgroupSize}..{ctx.MaxSubgroupSize}] " +
                $"ReqSg32={ctx.SupportsRequiredSubgroupSize32} Shuffle={ctx.SupportsSubgroupShuffle} | " +
                $"BDA={ctx.SupportsBufferDeviceAddress} | CoopMat={ctx.HasCooperativeMatrix} (F16={ctx.HasCooperativeMatrixF16}, I8={ctx.HasCooperativeMatrixI8}) | " +
                $"MaxPC={ctx.MaxPushConstantsSize} B");

            if (ctx.ApiVersion >= VulkanDriver.MakeVersion(1, 2, 0))
            {
                Assert.True(ctx.SupportsBufferDeviceAddress);
            }
        }

        Assert.True(hwCount > 0);
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void VulkanMegaArena_AndBdaZeroDescriptorPipeline_ExecuteAcrossAllHardwareDevices()
    {
        if (!VulkanDriver.IsAvailable() || !VulkanContext.IsSupported) return;

        var devices = VulkanContext.EnumerateDevices();
        int tested = 0;

        foreach (var dev in devices)
        {
            if (dev.DeviceType == VulkanDriver.VK_PHYSICAL_DEVICE_TYPE_CPU) continue;

            using var engine = new VulkanEngine(dev.Ordinal);
            engine.Initialize();
            if (!engine.SupportsBufferDeviceAddress) continue;

            // Use 8 MiB slabs (2 MiB aligned) in unit tests to exercise slab growth and Reset()
            using var arena = engine.CreateMegaArena(defaultSlabBytes: 8UL * 1024UL * 1024UL, preferHostMapped: false, hostCached: false);

            const int N = 4096;
            float[] a = new float[N];
            float[] b = new float[N];
            for (int i = 0; i < N; i++)
            {
                a[i] = i * 0.5f + 1.0f;
                b[i] = (N - i) * 0.25f - 3.0f;
            }

            VulkanBufferSlice sliceA = arena.AllocateCopy<float>(a);
            VulkanBufferSlice sliceB = arena.AllocateCopy<float>(b);
            VulkanBufferSlice sliceC = arena.AllocateZeroed((ulong)N * sizeof(float));

            Assert.True(sliceA.IsValid && sliceB.IsValid && sliceC.IsValid);
            Assert.True(sliceA.HasDeviceAddress && sliceB.HasDeviceAddress && sliceC.HasDeviceAddress);
            Assert.Equal(sliceA.BufferHandle, sliceB.BufferHandle);
            Assert.Equal(sliceB.BufferHandle, sliceC.BufferHandle);
            Assert.Equal(0UL, sliceA.Offset % 256UL);
            Assert.Equal(0UL, sliceB.Offset % 256UL);
            Assert.Equal(0UL, sliceC.Offset % 256UL);
            Assert.Equal(1, arena.SlabCount);

            uint reqSg = engine.SupportsRequiredSubgroupSize32 ? 32u : 0u;
            using var bdaPipe = engine.CreateBdaComputePipeline(VectorAddBdaSpirv, (uint)sizeof(VectorAddPushConstants), requiredSubgroupSize: reqSg);
            Assert.True(bdaPipe.UsesBufferDeviceAddress);
            Assert.Equal(IntPtr.Zero, bdaPipe.DescriptorSetLayoutHandle);
            Assert.Equal(0u, bdaPipe.StorageBufferCount);

            var pc = new VectorAddPushConstants
            {
                AddrA = sliceA.DeviceAddress,
                AddrB = sliceB.DeviceAddress,
                AddrC = sliceC.DeviceAddress,
                Count = N
            };

            engine.DispatchComputeBda(bdaPipe, in pc, groupCountX: (uint)((N + 63) / 64));

            float[] result = new float[N];
            arena.Download<float>(in sliceC, result);
            for (int i = 0; i < N; i++)
            {
                Assert.Equal(a[i] + b[i], result[i], precision: 4);
            }

            // Test VulkanCommandBatch multi-dispatch (C = A + B, then C2 = C + A) in a single submission
            VulkanBufferSlice sliceC2 = arena.AllocateZeroed((ulong)N * sizeof(float));
            var pc2 = new VectorAddPushConstants
            {
                AddrA = sliceC.DeviceAddress,
                AddrB = sliceA.DeviceAddress,
                AddrC = sliceC2.DeviceAddress,
                Count = N
            };

            using (var batch = new VulkanCommandBatch(engine.Context))
            {
                batch.Begin();
                batch.DispatchBda(bdaPipe, in pc, groupCountX: (uint)((N + 63) / 64));
                batch.BarrierCompute();
                batch.DispatchBda(bdaPipe, in pc2, groupCountX: (uint)((N + 63) / 64));
                batch.BarrierHostRead();
                batch.End();
                double elapsedMs = batch.SubmitAndWait();
                Assert.True(elapsedMs >= 0.0);
            }

            arena.Download<float>(in sliceC2, result);
            for (int i = 0; i < N; i++)
            {
                Assert.Equal((a[i] + b[i]) + a[i], result[i], precision: 4);
            }

            // Reset arena and verify cursor resets cleanly without releasing slab
            arena.Reset();
            Assert.Equal(0UL, arena.TotalAllocatedBytes);
            Assert.Equal(1, arena.SlabCount);

            tested++;
        }

        Assert.True(tested > 0);
    }
}
