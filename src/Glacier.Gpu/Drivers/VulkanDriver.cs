namespace Glacier.Gpu.Drivers;

using System;
using System.Runtime.InteropServices;
using System.Text;

/// <summary>
/// Direct, zero-dependency P/Invoke bindings to the native Vulkan driver (vulkan-1.dll on Windows, libvulkan.so.1 on Linux).
/// Uses strictly blittable structs and pointers for Native AOT compatibility.
/// </summary>
public static unsafe partial class VulkanDriver
{
    private const string VulkanLib = "vulkan-1.dll";

    public const int VK_SUCCESS = 0;
    public const int VK_NOT_READY = 1;
    public const uint VK_TRUE = 1;
    public const int VK_STRUCTURE_TYPE_APPLICATION_INFO = 0;
    public const int VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1;
    public const int VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2;
    public const int VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3;
    public const int VK_STRUCTURE_TYPE_SUBMIT_INFO = 4;
    public const int VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12;
    public const int VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5;
    public const int VK_STRUCTURE_TYPE_FENCE_CREATE_INFO = 8;
    public const uint VK_FENCE_CREATE_SIGNALED_BIT = 0x00000001;
    public const int VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16;
    public const int VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29;
    public const int VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30;
    public const int VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32;
    public const int VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33;
    public const int VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34;
    public const int VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35;
    public const int VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39;
    public const int VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40;
    public const int VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42;
    public const int VK_STRUCTURE_TYPE_MEMORY_BARRIER = 46;
    public const int VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 = 1000059000;
    public const int VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 = 1000059001;
    public const int VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES = 1000094000;
    public const int VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES = 1000083000;
    public const int VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES = 1000082000;
    public const int VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES = 1000225000;
    public const int VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO = 1000225001;
    public const int VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES = 1000225002;
    public const int VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES = 1000257000;
    public const int VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO = 1000244001;
    public const int VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO = 1000060000;
    public const int VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO = 17;
    public const int VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES = 1000280000;
    public const int VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR = 1000280000;
    public const int VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR = 1000506000;
    public const int VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR = 1000506002;

    public const string VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME = "VK_KHR_shader_integer_dot_product";
    public const string VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME = "VK_KHR_cooperative_matrix";
    public const string VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME = "VK_KHR_buffer_device_address";
    public const string VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME = "VK_EXT_subgroup_size_control";
    public const string VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME = "VK_KHR_shader_float16_int8";
    public const string VK_KHR_16BIT_STORAGE_EXTENSION_NAME = "VK_KHR_16bit_storage";

    public const uint VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT = 0x00000001;
    public const uint VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT = 0x00000002;
    public const uint VK_SUBGROUP_FEATURE_BASIC_BIT = 0x00000001;
    public const uint VK_SUBGROUP_FEATURE_SHUFFLE_BIT = 0x00000010;
    public const int VK_SCOPE_SUBGROUP_KHR = 3;
    public const int VK_COMPONENT_TYPE_FLOAT16_KHR = 0;
    public const int VK_COMPONENT_TYPE_FLOAT32_KHR = 1;
    public const int VK_COMPONENT_TYPE_SINT8_KHR = 3;
    public const int VK_COMPONENT_TYPE_SINT32_KHR = 5;

    public const uint VK_PHYSICAL_DEVICE_TYPE_OTHER = 0;
    public const uint VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1;
    public const uint VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2;
    public const uint VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU = 3;
    public const uint VK_PHYSICAL_DEVICE_TYPE_CPU = 4;

    public const uint VK_QUEUE_COMPUTE_BIT = 0x00000002;
    public const uint VK_BUFFER_USAGE_TRANSFER_SRC_BIT = 0x00000001;
    public const uint VK_BUFFER_USAGE_TRANSFER_DST_BIT = 0x00000002;
    public const uint VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x00000020;
    public const uint VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT = 0x00000100;
    public const uint VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT = 0x00020000;
    public const uint VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT = 0x00000002;
    public const uint VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 0x00000001;
    public const uint VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x00000002;
    public const uint VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x00000004;
    public const uint VK_MEMORY_PROPERTY_HOST_CACHED_BIT = 0x00000008;
    public const uint VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD = 0x00000080;
    public const uint VK_MEMORY_HEAP_DEVICE_LOCAL_BIT = 0x00000001;
    public const int VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18;
    public const int VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7;
    public const uint VK_SHADER_STAGE_COMPUTE_BIT = 0x00000020;
    public const int VK_PIPELINE_BIND_POINT_COMPUTE = 1;
    public const uint VK_ACCESS_INDIRECT_COMMAND_READ_BIT = 0x00000001;
    public const uint VK_ACCESS_SHADER_READ_BIT = 0x00000020;
    public const uint VK_ACCESS_SHADER_WRITE_BIT = 0x00000040;
    public const uint VK_ACCESS_TRANSFER_READ_BIT = 0x00000800;
    public const uint VK_ACCESS_TRANSFER_WRITE_BIT = 0x00001000;
    public const uint VK_ACCESS_HOST_READ_BIT = 0x00002000;
    public const uint VK_ACCESS_HOST_WRITE_BIT = 0x00004000;
    public const uint VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT = 0x00000002;
    public const uint VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x00000800;
    public const uint VK_PIPELINE_STAGE_TRANSFER_BIT = 0x00001000;
    public const uint VK_PIPELINE_STAGE_HOST_BIT = 0x00004000;
    public const uint VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 0x00000001;
    public const uint VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT = 1;
    public const ulong VK_WHOLE_SIZE = ~0UL;

    static VulkanDriver()
    {
        NativeDriverResolver.EnsureRegistered();
    }

    private static readonly Lazy<bool> _isAvailable = new(() =>
    {
        try
        {
            if (OperatingSystem.IsWindows())
            {
                return NativeLibrary.TryLoad("vulkan-1.dll", typeof(VulkanDriver).Assembly, DllImportSearchPath.System32, out IntPtr handle) && handle != IntPtr.Zero;
            }
            else if (RuntimeInformation.IsOSPlatform(OSPlatform.Linux))
            {
                return (NativeLibrary.TryLoad("libvulkan.so.1", out IntPtr handle) ||
                        NativeLibrary.TryLoad("libvulkan.so", out handle)) && handle != IntPtr.Zero;
            }
            return false;
        }
        catch
        {
            return false;
        }
    });

    public static bool IsAvailable() => _isAvailable.Value;

    [StructLayout(LayoutKind.Sequential)]
    public struct VkApplicationInfo
    {
        public int sType;
        public IntPtr pNext;
        public IntPtr pApplicationName;
        public uint applicationVersion;
        public IntPtr pEngineName;
        public uint engineVersion;
        public uint apiVersion;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkInstanceCreateInfo
    {
        public int sType;
        public IntPtr pNext;
        public uint flags;
        public IntPtr pApplicationInfo;
        public uint enabledLayerCount;
        public IntPtr ppEnabledLayerNames;
        public uint enabledExtensionCount;
        public IntPtr ppEnabledExtensionNames;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkPhysicalDeviceProperties
    {
        public uint apiVersion;
        public uint driverVersion;
        public uint vendorID;
        public uint deviceID;
        public uint deviceType;
        public fixed byte deviceNameBytes[256];
        public fixed byte pipelineCacheUUID[16];
        public VkPhysicalDeviceLimits limits;
        public VkPhysicalDeviceSparseProperties sparseProperties;

        public string GetDeviceName()
        {
            fixed (byte* ptr = deviceNameBytes)
            {
                int len = 0;
                while (len < 256 && ptr[len] != 0) len++;
                return Encoding.UTF8.GetString(ptr, len);
            }
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkPhysicalDeviceLimits
    {
        public uint maxImageDimension1D;
        public uint maxImageDimension2D;
        public uint maxImageDimension3D;
        public uint maxImageDimensionCube;
        public uint maxImageArrayLayers;
        public uint maxTexelBufferElements;
        public uint maxUniformBufferRange;
        public uint maxStorageBufferRange;
        public uint maxPushConstantsSize;
        public uint maxMemoryAllocationCount;
        public uint maxSamplerAllocationCount;
        public ulong bufferImageGranularity;
        public ulong sparseAddressSpaceSize;
        public uint maxBoundDescriptorSets;
        public uint maxPerStageDescriptorSamplers;
        public uint maxPerStageDescriptorUniformBuffers;
        public uint maxPerStageDescriptorStorageBuffers;
        public uint maxPerStageDescriptorSampledImages;
        public uint maxPerStageDescriptorStorageImages;
        public uint maxPerStageDescriptorInputAttachments;
        public uint maxPerStageResources;
        public uint maxDescriptorSetSamplers;
        public uint maxDescriptorSetUniformBuffers;
        public uint maxDescriptorSetUniformBuffersDynamic;
        public uint maxDescriptorSetStorageBuffers;
        public uint maxDescriptorSetStorageBuffersDynamic;
        public uint maxDescriptorSetSampledImages;
        public uint maxDescriptorSetStorageImages;
        public uint maxDescriptorSetInputAttachments;
        public uint maxVertexInputAttributes;
        public uint maxVertexInputBindings;
        public uint maxVertexInputAttributeOffset;
        public uint maxVertexInputBindingStride;
        public uint maxVertexOutputComponents;
        public uint maxTessellationGenerationLevel;
        public uint maxTessellationPatchSize;
        public uint maxTessellationControlPerVertexInputComponents;
        public uint maxTessellationControlPerVertexOutputComponents;
        public uint maxTessellationControlPerPatchOutputComponents;
        public uint maxTessellationControlTotalOutputComponents;
        public uint maxTessellationEvaluationInputComponents;
        public uint maxTessellationEvaluationOutputComponents;
        public uint maxGeometryShaderInvocations;
        public uint maxGeometryInputComponents;
        public uint maxGeometryOutputComponents;
        public uint maxGeometryOutputVertices;
        public uint maxGeometryTotalOutputComponents;
        public uint maxFragmentInputComponents;
        public uint maxFragmentOutputAttachments;
        public uint maxFragmentDualSrcAttachments;
        public uint maxFragmentCombinedOutputResources;
        public uint maxComputeSharedMemorySize;
        public fixed uint maxComputeWorkGroupCount[3];
        public uint maxComputeWorkGroupInvocations;
        public fixed uint maxComputeWorkGroupSize[3];
        public uint subPixelPrecisionBits;
        public uint subTexelPrecisionBits;
        public uint mipmapPrecisionBits;
        public uint maxDrawIndexedIndexValue;
        public uint maxDrawIndirectCount;
        public float maxSamplerLodBias;
        public float maxSamplerAnisotropy;
        public uint maxViewports;
        public fixed uint maxViewportDimensions[2];
        public fixed float viewportBoundsRange[2];
        public uint viewportSubPixelBits;
        public nuint minMemoryMapAlignment;
        public ulong minTexelBufferOffsetAlignment;
        public ulong minUniformBufferOffsetAlignment;
        public ulong minStorageBufferOffsetAlignment;
        public int minTexelOffset;
        public uint maxTexelOffset;
        public int minTexelGatherOffset;
        public uint maxTexelGatherOffset;
        public float minInterpolationOffset;
        public float maxInterpolationOffset;
        public uint subPixelInterpolationOffsetBits;
        public uint maxFramebufferWidth;
        public uint maxFramebufferHeight;
        public uint maxFramebufferLayers;
        public uint framebufferColorSampleCounts;
        public uint framebufferDepthSampleCounts;
        public uint framebufferStencilSampleCounts;
        public uint framebufferNoAttachmentsSampleCounts;
        public uint maxColorAttachments;
        public uint sampledImageColorSampleCounts;
        public uint sampledImageIntegerSampleCounts;
        public uint sampledImageDepthSampleCounts;
        public uint sampledImageStencilSampleCounts;
        public uint storageImageSampleCounts;
        public uint maxSampleMaskWords;
        public uint timestampComputeAndGraphics;
        public float timestampPeriod;
        public uint maxClipDistances;
        public uint maxCullDistances;
        public uint maxCombinedClipAndCullDistances;
        public uint discreteQueuePriorities;
        public fixed float pointSizeRange[2];
        public fixed float lineWidthRange[2];
        public float pointSizeGranularity;
        public float lineWidthGranularity;
        public uint strictLines;
        public uint standardSampleLocations;
        public ulong optimalBufferCopyOffsetAlignment;
        public ulong optimalBufferCopyRowPitchAlignment;
        public ulong nonCoherentAtomSize;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkPhysicalDeviceSparseProperties
    {
        public uint residencyStandard2DBlockShape;
        public uint residencyStandard2DMultisampleBlockShape;
        public uint residencyStandard3DBlockShape;
        public uint residencyAlignedMipSize;
        public uint residencyNonResidentStrict;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkQueueFamilyProperties
    {
        public uint queueFlags;
        public uint queueCount;
        public uint timestampValidBits;
        public uint minImageTransferGranularityWidth;
        public uint minImageTransferGranularityHeight;
        public uint minImageTransferGranularityDepth;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkMemoryType
    {
        public uint propertyFlags;
        public uint heapIndex;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkMemoryHeap
    {
        public ulong size;
        public uint flags;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkPhysicalDeviceMemoryProperties
    {
        public uint memoryTypeCount;
        public fixed byte memoryTypes[256];
        public uint memoryHeapCount;
        public fixed byte memoryHeaps[256];
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkDeviceQueueCreateInfo
    {
        public int sType;
        public IntPtr pNext;
        public uint flags;
        public uint queueFamilyIndex;
        public uint queueCount;
        public IntPtr pQueuePriorities;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkDeviceCreateInfo
    {
        public int sType;
        public IntPtr pNext;
        public uint flags;
        public uint queueCreateInfoCount;
        public IntPtr pQueueCreateInfos;
        public uint enabledLayerCount;
        public IntPtr ppEnabledLayerNames;
        public uint enabledExtensionCount;
        public IntPtr ppEnabledExtensionNames;
        public IntPtr pEnabledFeatures;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkBufferCreateInfo
    {
        public int sType;
        public IntPtr pNext;
        public uint flags;
        public ulong size;
        public uint usage;
        public int sharingMode;
        public uint queueFamilyIndexCount;
        public IntPtr pQueueFamilyIndices;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkMemoryRequirements
    {
        public ulong size;
        public ulong alignment;
        public uint memoryTypeBits;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkMemoryAllocateInfo
    {
        public int sType;
        public IntPtr pNext;
        public ulong allocationSize;
        public uint memoryTypeIndex;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkCommandPoolCreateInfo
    {
        public int sType;
        public IntPtr pNext;
        public uint flags;
        public uint queueFamilyIndex;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkCommandBufferAllocateInfo
    {
        public int sType;
        public IntPtr pNext;
        public IntPtr commandPool;
        public int level;
        public uint commandBufferCount;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkCommandBufferBeginInfo
    {
        public int sType;
        public IntPtr pNext;
        public uint flags;
        public IntPtr pInheritanceInfo;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkSubmitInfo
    {
        public int sType;
        public IntPtr pNext;
        public uint waitSemaphoreCount;
        public IntPtr pWaitSemaphores;
        public IntPtr pWaitDstStageMask;
        public uint commandBufferCount;
        public IntPtr pCommandBuffers;
        public uint signalSemaphoreCount;
        public IntPtr pSignalSemaphores;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkFenceCreateInfo
    {
        public int sType;
        public IntPtr pNext;
        public uint flags;
    }

    [LibraryImport(VulkanLib, EntryPoint = "vkCreateInstance")]
    public static partial int CreateInstance(ref VkInstanceCreateInfo pCreateInfo, IntPtr pAllocator, out IntPtr pInstance);

    [LibraryImport(VulkanLib, EntryPoint = "vkDestroyInstance")]
    public static partial void DestroyInstance(IntPtr instance, IntPtr pAllocator);

    [LibraryImport(VulkanLib, EntryPoint = "vkEnumeratePhysicalDevices")]
    public static partial int EnumeratePhysicalDevices(IntPtr instance, ref uint pPhysicalDeviceCount, IntPtr* pPhysicalDevices);

    public static int EnumeratePhysicalDevices(IntPtr instance, ref uint pPhysicalDeviceCount, IntPtr[]? pPhysicalDevices)
    {
        if (pPhysicalDevices == null)
        {
            return EnumeratePhysicalDevices(instance, ref pPhysicalDeviceCount, (IntPtr*)null);
        }
        fixed (IntPtr* pDevs = pPhysicalDevices)
        {
            return EnumeratePhysicalDevices(instance, ref pPhysicalDeviceCount, pDevs);
        }
    }

    [LibraryImport(VulkanLib, EntryPoint = "vkGetPhysicalDeviceProperties")]
    private static partial void GetPhysicalDevicePropertiesNative(IntPtr physicalDevice, VkPhysicalDeviceProperties* pProperties);

    public static void GetPhysicalDeviceProperties(IntPtr physicalDevice, out VkPhysicalDeviceProperties pProperties)
    {
        VkPhysicalDeviceProperties props = default;
        GetPhysicalDevicePropertiesNative(physicalDevice, &props);
        pProperties = props;
    }

    [LibraryImport(VulkanLib, EntryPoint = "vkGetPhysicalDeviceQueueFamilyProperties")]
    public static partial void GetPhysicalDeviceQueueFamilyProperties(IntPtr physicalDevice, ref uint pQueueFamilyPropertyCount, VkQueueFamilyProperties* pQueueFamilyProperties);

    public static void GetPhysicalDeviceQueueFamilyProperties(IntPtr physicalDevice, ref uint pQueueFamilyPropertyCount, VkQueueFamilyProperties[]? pQueueFamilyProperties)
    {
        if (pQueueFamilyProperties == null)
        {
            GetPhysicalDeviceQueueFamilyProperties(physicalDevice, ref pQueueFamilyPropertyCount, (VkQueueFamilyProperties*)null);
            return;
        }
        fixed (VkQueueFamilyProperties* pProps = pQueueFamilyProperties)
        {
            GetPhysicalDeviceQueueFamilyProperties(physicalDevice, ref pQueueFamilyPropertyCount, pProps);
        }
    }

    [LibraryImport(VulkanLib, EntryPoint = "vkGetPhysicalDeviceMemoryProperties")]
    private static partial void GetPhysicalDeviceMemoryPropertiesNative(IntPtr physicalDevice, VkPhysicalDeviceMemoryProperties* pMemoryProperties);

    public static void GetPhysicalDeviceMemoryProperties(IntPtr physicalDevice, out VkPhysicalDeviceMemoryProperties pMemoryProperties)
    {
        VkPhysicalDeviceMemoryProperties props = default;
        GetPhysicalDeviceMemoryPropertiesNative(physicalDevice, &props);
        pMemoryProperties = props;
    }

    [LibraryImport(VulkanLib, EntryPoint = "vkCreateDevice")]
    public static partial int CreateDevice(IntPtr physicalDevice, ref VkDeviceCreateInfo pCreateInfo, IntPtr pAllocator, out IntPtr pDevice);

    [LibraryImport(VulkanLib, EntryPoint = "vkDestroyDevice")]
    public static partial void DestroyDevice(IntPtr device, IntPtr pAllocator);

    [LibraryImport(VulkanLib, EntryPoint = "vkGetDeviceQueue")]
    public static partial void GetDeviceQueue(IntPtr device, uint queueFamilyIndex, uint queueIndex, out IntPtr pQueue);

    [LibraryImport(VulkanLib, EntryPoint = "vkDeviceWaitIdle")]
    public static partial int DeviceWaitIdle(IntPtr device);

    [LibraryImport(VulkanLib, EntryPoint = "vkQueueWaitIdle")]
    public static partial int QueueWaitIdle(IntPtr queue);

    [LibraryImport(VulkanLib, EntryPoint = "vkCreateBuffer")]
    public static partial int CreateBuffer(IntPtr device, ref VkBufferCreateInfo pCreateInfo, IntPtr pAllocator, out IntPtr pBuffer);

    [LibraryImport(VulkanLib, EntryPoint = "vkDestroyBuffer")]
    public static partial void DestroyBuffer(IntPtr device, IntPtr buffer, IntPtr pAllocator);

    [LibraryImport(VulkanLib, EntryPoint = "vkGetBufferMemoryRequirements")]
    public static partial void GetBufferMemoryRequirements(IntPtr device, IntPtr buffer, out VkMemoryRequirements pMemoryRequirements);

    [LibraryImport(VulkanLib, EntryPoint = "vkAllocateMemory")]
    public static partial int AllocateMemory(IntPtr device, ref VkMemoryAllocateInfo pAllocateInfo, IntPtr pAllocator, out IntPtr pMemory);

    [LibraryImport(VulkanLib, EntryPoint = "vkFreeMemory")]
    public static partial void FreeMemory(IntPtr device, IntPtr memory, IntPtr pAllocator);

    [LibraryImport(VulkanLib, EntryPoint = "vkBindBufferMemory")]
    public static partial int BindBufferMemory(IntPtr device, IntPtr buffer, IntPtr memory, ulong memoryOffset);

    [LibraryImport(VulkanLib, EntryPoint = "vkMapMemory")]
    public static partial int MapMemory(IntPtr device, IntPtr memory, ulong offset, ulong size, uint flags, out IntPtr ppData);

    [LibraryImport(VulkanLib, EntryPoint = "vkUnmapMemory")]
    public static partial void UnmapMemory(IntPtr device, IntPtr memory);

    [LibraryImport(VulkanLib, EntryPoint = "vkCreateCommandPool")]
    public static partial int CreateCommandPool(IntPtr device, ref VkCommandPoolCreateInfo pCreateInfo, IntPtr pAllocator, out IntPtr pCommandPool);

    [LibraryImport(VulkanLib, EntryPoint = "vkDestroyCommandPool")]
    public static partial void DestroyCommandPool(IntPtr device, IntPtr commandPool, IntPtr pAllocator);

    [LibraryImport(VulkanLib, EntryPoint = "vkAllocateCommandBuffers")]
    public static partial int AllocateCommandBuffers(IntPtr device, ref VkCommandBufferAllocateInfo pAllocateInfo, IntPtr* pCommandBuffers);

    [LibraryImport(VulkanLib, EntryPoint = "vkFreeCommandBuffers")]
    public static partial void FreeCommandBuffers(IntPtr device, IntPtr commandPool, uint commandBufferCount, IntPtr* pCommandBuffers);

    public static int AllocateCommandBuffers(IntPtr device, ref VkCommandBufferAllocateInfo pAllocateInfo, IntPtr[] pCommandBuffers)
    {
        ArgumentNullException.ThrowIfNull(pCommandBuffers);
        fixed (IntPtr* pCmds = pCommandBuffers)
        {
            return AllocateCommandBuffers(device, ref pAllocateInfo, pCmds);
        }
    }

    [LibraryImport(VulkanLib, EntryPoint = "vkBeginCommandBuffer")]
    public static partial int BeginCommandBuffer(IntPtr commandBuffer, ref VkCommandBufferBeginInfo pBeginInfo);

    [LibraryImport(VulkanLib, EntryPoint = "vkEndCommandBuffer")]
    public static partial int EndCommandBuffer(IntPtr commandBuffer);

    [LibraryImport(VulkanLib, EntryPoint = "vkQueueSubmit")]
    public static partial int QueueSubmit(IntPtr queue, uint submitCount, VkSubmitInfo* pSubmits, IntPtr fence);

    [LibraryImport(VulkanLib, EntryPoint = "vkQueueSubmit")]
    public static partial int QueueSubmit(IntPtr queue, uint submitCount, ref VkSubmitInfo pSubmits, IntPtr fence);

    [LibraryImport(VulkanLib, EntryPoint = "vkCreateFence")]
    public static partial int CreateFence(IntPtr device, ref VkFenceCreateInfo pCreateInfo, IntPtr pAllocator, out IntPtr pFence);

    [LibraryImport(VulkanLib, EntryPoint = "vkDestroyFence")]
    public static partial void DestroyFence(IntPtr device, IntPtr fence, IntPtr pAllocator);

    [LibraryImport(VulkanLib, EntryPoint = "vkResetFences")]
    public static partial int ResetFences(IntPtr device, uint fenceCount, IntPtr* pFences);

    public static int ResetFences(IntPtr device, uint fenceCount, ref IntPtr pFence)
    {
        fixed (IntPtr* ptr = &pFence)
        {
            return ResetFences(device, fenceCount, ptr);
        }
    }

    [LibraryImport(VulkanLib, EntryPoint = "vkWaitForFences")]
    public static partial int WaitForFences(IntPtr device, uint fenceCount, IntPtr* pFences, uint waitAll, ulong timeout);

    public static int WaitForFences(IntPtr device, uint fenceCount, ref IntPtr pFence, uint waitAll, ulong timeout)
    {
        fixed (IntPtr* ptr = &pFence)
        {
            return WaitForFences(device, fenceCount, ptr, waitAll, timeout);
        }
    }

    [LibraryImport(VulkanLib, EntryPoint = "vkGetFenceStatus")]
    public static partial int GetFenceStatus(IntPtr device, IntPtr fence);

    [StructLayout(LayoutKind.Sequential)]
    public struct VkShaderModuleCreateInfo
    {
        public int sType;
        public IntPtr pNext;
        public uint flags;
        public nuint codeSize;
        public IntPtr pCode;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkDescriptorSetLayoutBinding
    {
        public uint binding;
        public int descriptorType;
        public uint descriptorCount;
        public uint stageFlags;
        public IntPtr pImmutableSamplers;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkDescriptorSetLayoutCreateInfo
    {
        public int sType;
        public IntPtr pNext;
        public uint flags;
        public uint bindingCount;
        public IntPtr pBindings;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkPushConstantRange
    {
        public uint stageFlags;
        public uint offset;
        public uint size;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkPipelineLayoutCreateInfo
    {
        public int sType;
        public IntPtr pNext;
        public uint flags;
        public uint setLayoutCount;
        public IntPtr pSetLayouts;
        public uint pushConstantRangeCount;
        public IntPtr pPushConstantRanges;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkPipelineShaderStageCreateInfo
    {
        public int sType;
        public IntPtr pNext;
        public uint flags;
        public uint stage;
        public IntPtr module;
        public IntPtr pName;
        public IntPtr pSpecializationInfo;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkComputePipelineCreateInfo
    {
        public int sType;
        public IntPtr pNext;
        public uint flags;
        public VkPipelineShaderStageCreateInfo stage;
        public IntPtr layout;
        public IntPtr basePipelineHandle;
        public int basePipelineIndex;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkDescriptorPoolSize
    {
        public int type;
        public uint descriptorCount;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkDescriptorPoolCreateInfo
    {
        public int sType;
        public IntPtr pNext;
        public uint flags;
        public uint maxSets;
        public uint poolSizeCount;
        public IntPtr pPoolSizes;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkDescriptorSetAllocateInfo
    {
        public int sType;
        public IntPtr pNext;
        public IntPtr descriptorPool;
        public uint descriptorSetCount;
        public IntPtr pSetLayouts;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkDescriptorBufferInfo
    {
        public IntPtr buffer;
        public ulong offset;
        public ulong range;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkWriteDescriptorSet
    {
        public int sType;
        public IntPtr pNext;
        public IntPtr dstSet;
        public uint dstBinding;
        public uint dstArrayElement;
        public uint descriptorCount;
        public int descriptorType;
        public IntPtr pImageInfo;
        public IntPtr pBufferInfo;
        public IntPtr pTexelBufferView;
    }

    [LibraryImport(VulkanLib, EntryPoint = "vkCreateShaderModule")]
    public static partial int CreateShaderModule(IntPtr device, ref VkShaderModuleCreateInfo pCreateInfo, IntPtr pAllocator, out IntPtr pShaderModule);

    [LibraryImport(VulkanLib, EntryPoint = "vkDestroyShaderModule")]
    public static partial void DestroyShaderModule(IntPtr device, IntPtr shaderModule, IntPtr pAllocator);

    [LibraryImport(VulkanLib, EntryPoint = "vkCreateDescriptorSetLayout")]
    public static partial int CreateDescriptorSetLayout(IntPtr device, ref VkDescriptorSetLayoutCreateInfo pCreateInfo, IntPtr pAllocator, out IntPtr pSetLayout);

    [LibraryImport(VulkanLib, EntryPoint = "vkDestroyDescriptorSetLayout")]
    public static partial void DestroyDescriptorSetLayout(IntPtr device, IntPtr descriptorSetLayout, IntPtr pAllocator);

    [LibraryImport(VulkanLib, EntryPoint = "vkCreatePipelineLayout")]
    public static partial int CreatePipelineLayout(IntPtr device, ref VkPipelineLayoutCreateInfo pCreateInfo, IntPtr pAllocator, out IntPtr pPipelineLayout);

    [LibraryImport(VulkanLib, EntryPoint = "vkDestroyPipelineLayout")]
    public static partial void DestroyPipelineLayout(IntPtr device, IntPtr pipelineLayout, IntPtr pAllocator);

    [LibraryImport(VulkanLib, EntryPoint = "vkCreateComputePipelines")]
    public static partial int CreateComputePipelines(IntPtr device, IntPtr pipelineCache, uint createInfoCount, VkComputePipelineCreateInfo* pCreateInfos, IntPtr pAllocator, IntPtr* pPipelines);

    public static int CreateComputePipelines(IntPtr device, IntPtr pipelineCache, uint createInfoCount, VkComputePipelineCreateInfo[] pCreateInfos, IntPtr pAllocator, IntPtr[] pPipelines)
    {
        ArgumentNullException.ThrowIfNull(pCreateInfos);
        ArgumentNullException.ThrowIfNull(pPipelines);
        fixed (VkComputePipelineCreateInfo* pIn = pCreateInfos)
        fixed (IntPtr* pOut = pPipelines)
        {
            return CreateComputePipelines(device, pipelineCache, createInfoCount, pIn, pAllocator, pOut);
        }
    }

    [LibraryImport(VulkanLib, EntryPoint = "vkDestroyPipeline")]
    public static partial void DestroyPipeline(IntPtr device, IntPtr pipeline, IntPtr pAllocator);

    [LibraryImport(VulkanLib, EntryPoint = "vkCreateDescriptorPool")]
    public static partial int CreateDescriptorPool(IntPtr device, ref VkDescriptorPoolCreateInfo pCreateInfo, IntPtr pAllocator, out IntPtr pDescriptorPool);

    [LibraryImport(VulkanLib, EntryPoint = "vkDestroyDescriptorPool")]
    public static partial void DestroyDescriptorPool(IntPtr device, IntPtr descriptorPool, IntPtr pAllocator);

    [LibraryImport(VulkanLib, EntryPoint = "vkAllocateDescriptorSets")]
    public static partial int AllocateDescriptorSets(IntPtr device, ref VkDescriptorSetAllocateInfo pAllocateInfo, IntPtr* pDescriptorSets);

    public static int AllocateDescriptorSets(IntPtr device, ref VkDescriptorSetAllocateInfo pAllocateInfo, IntPtr[] pDescriptorSets)
    {
        ArgumentNullException.ThrowIfNull(pDescriptorSets);
        fixed (IntPtr* pSets = pDescriptorSets)
        {
            return AllocateDescriptorSets(device, ref pAllocateInfo, pSets);
        }
    }

    [LibraryImport(VulkanLib, EntryPoint = "vkUpdateDescriptorSets")]
    public static partial void UpdateDescriptorSets(IntPtr device, uint descriptorWriteCount, VkWriteDescriptorSet* pDescriptorWrites, uint descriptorCopyCount, IntPtr pDescriptorCopies);

    public static void UpdateDescriptorSets(IntPtr device, uint descriptorWriteCount, VkWriteDescriptorSet[] pDescriptorWrites, uint descriptorCopyCount, IntPtr pDescriptorCopies)
    {
        ArgumentNullException.ThrowIfNull(pDescriptorWrites);
        fixed (VkWriteDescriptorSet* pWrites = pDescriptorWrites)
        {
            UpdateDescriptorSets(device, descriptorWriteCount, pWrites, descriptorCopyCount, pDescriptorCopies);
        }
    }

    [LibraryImport(VulkanLib, EntryPoint = "vkCmdBindPipeline")]
    public static partial void CmdBindPipeline(IntPtr commandBuffer, int pipelineBindPoint, IntPtr pipeline);

    [LibraryImport(VulkanLib, EntryPoint = "vkCmdBindDescriptorSets")]
    public static partial void CmdBindDescriptorSets(IntPtr commandBuffer, int pipelineBindPoint, IntPtr layout, uint firstSet, uint descriptorSetCount, IntPtr* pDescriptorSets, uint dynamicOffsetCount, IntPtr pDynamicOffsets);

    public static void CmdBindDescriptorSets(IntPtr commandBuffer, int pipelineBindPoint, IntPtr layout, uint firstSet, uint descriptorSetCount, IntPtr[] pDescriptorSets, uint dynamicOffsetCount, IntPtr pDynamicOffsets)
    {
        ArgumentNullException.ThrowIfNull(pDescriptorSets);
        fixed (IntPtr* pSets = pDescriptorSets)
        {
            CmdBindDescriptorSets(commandBuffer, pipelineBindPoint, layout, firstSet, descriptorSetCount, pSets, dynamicOffsetCount, pDynamicOffsets);
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkBufferCopy
    {
        public ulong srcOffset;
        public ulong dstOffset;
        public ulong size;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkMemoryBarrier
    {
        public int sType;
        public IntPtr pNext;
        public uint srcAccessMask;
        public uint dstAccessMask;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkExtensionProperties
    {
        public fixed byte extensionNameBytes[256];
        public uint specVersion;

        public string GetExtensionName()
        {
            fixed (byte* ptr = extensionNameBytes)
            {
                int len = 0;
                while (len < 256 && ptr[len] != 0) len++;
                return Encoding.UTF8.GetString(ptr, len);
            }
        }
    }

    /// <summary>
    /// Vulkan 1.1+ extensible physical device feature query root struct (<c>sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2</c>).
    /// Contains the 55 <c>VkBool32</c> core 1.0 feature flags plus <c>pNext</c> chain pointer.
    /// </summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct VkPhysicalDeviceFeatures2
    {
        public int sType;
        public IntPtr pNext;
        public fixed uint features[55];
    }

    /// <summary>
    /// Vulkan 1.3 core / <c>VK_KHR_shader_integer_dot_product</c> feature query &amp; enable struct
    /// (<c>sType = 1000280000</c>).
    /// </summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct VkPhysicalDeviceShaderIntegerDotProductFeatures
    {
        public int sType;
        public IntPtr pNext;
        public uint shaderIntegerDotProduct;
    }

    /// <summary>
    /// <c>VK_KHR_cooperative_matrix</c> feature query &amp; enable struct (<c>sType = 1000506000</c>).
    /// </summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct VkPhysicalDeviceCooperativeMatrixFeaturesKHR
    {
        public int sType;
        public IntPtr pNext;
        public uint cooperativeMatrix;
        public uint cooperativeMatrixRobustBufferAccess;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkCooperativeMatrixPropertiesKHR
    {
        public int sType;
        public IntPtr pNext;
        public uint MSize;
        public uint NSize;
        public uint KSize;
        public int AType;
        public int BType;
        public int CType;
        public int ResultType;
        public uint saturatingAccumulation;
        public int scope;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkPhysicalDeviceProperties2
    {
        public int sType;
        public IntPtr pNext;
        public VkPhysicalDeviceProperties properties;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkPhysicalDeviceSubgroupProperties
    {
        public int sType;
        public IntPtr pNext;
        public uint subgroupSize;
        public uint supportedStages;
        public uint supportedOperations;
        public uint quadOperationsInAllStages;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkPhysicalDeviceSubgroupSizeControlProperties
    {
        public int sType;
        public IntPtr pNext;
        public uint minSubgroupSize;
        public uint maxSubgroupSize;
        public uint maxComputeWorkgroupSubgroups;
        public uint requiredSubgroupSizeStages;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkPhysicalDeviceSubgroupSizeControlFeatures
    {
        public int sType;
        public IntPtr pNext;
        public uint subgroupSizeControl;
        public uint computeFullSubgroups;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkPipelineShaderStageRequiredSubgroupSizeCreateInfo
    {
        public int sType;
        public IntPtr pNext;
        public uint requiredSubgroupSize;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkPhysicalDevice16BitStorageFeatures
    {
        public int sType;
        public IntPtr pNext;
        public uint storageBuffer16BitAccess;
        public uint uniformAndStorageBuffer16BitAccess;
        public uint storagePushConstant16;
        public uint storageInputOutput16;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkPhysicalDeviceShaderFloat16Int8Features
    {
        public int sType;
        public IntPtr pNext;
        public uint shaderFloat16;
        public uint shaderInt8;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkPhysicalDeviceBufferDeviceAddressFeatures
    {
        public int sType;
        public IntPtr pNext;
        public uint bufferDeviceAddress;
        public uint bufferDeviceAddressCaptureReplay;
        public uint bufferDeviceAddressMultiDevice;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkMemoryAllocateFlagsInfo
    {
        public int sType;
        public IntPtr pNext;
        public uint flags;
        public uint deviceMask;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkBufferDeviceAddressInfo
    {
        public int sType;
        public IntPtr pNext;
        public IntPtr buffer;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct VkPipelineCacheCreateInfo
    {
        public int sType;
        public IntPtr pNext;
        public uint flags;
        public nuint initialDataSize;
        public IntPtr pInitialData;
    }

    [LibraryImport(VulkanLib, EntryPoint = "vkGetPhysicalDeviceProperties2")]
    private static partial void GetPhysicalDeviceProperties2Native(IntPtr physicalDevice, VkPhysicalDeviceProperties2* pProperties);

    public static void GetPhysicalDeviceProperties2(IntPtr physicalDevice, ref VkPhysicalDeviceProperties2 pProperties)
    {
        fixed (VkPhysicalDeviceProperties2* ptr = &pProperties)
        {
            GetPhysicalDeviceProperties2Native(physicalDevice, ptr);
        }
    }

    [LibraryImport(VulkanLib, EntryPoint = "vkGetPhysicalDeviceFeatures2")]
    private static partial void GetPhysicalDeviceFeatures2Native(IntPtr physicalDevice, VkPhysicalDeviceFeatures2* pFeatures);

    public static void GetPhysicalDeviceFeatures2(IntPtr physicalDevice, ref VkPhysicalDeviceFeatures2 pFeatures)
    {
        fixed (VkPhysicalDeviceFeatures2* ptr = &pFeatures)
        {
            GetPhysicalDeviceFeatures2Native(physicalDevice, ptr);
        }
    }

    [LibraryImport(VulkanLib, EntryPoint = "vkGetInstanceProcAddr", StringMarshalling = StringMarshalling.Utf8)]
    public static partial IntPtr GetInstanceProcAddr(IntPtr instance, string pName);

    [LibraryImport(VulkanLib, EntryPoint = "vkGetDeviceProcAddr", StringMarshalling = StringMarshalling.Utf8)]
    public static partial IntPtr GetDeviceProcAddr(IntPtr device, string pName);

    [LibraryImport(VulkanLib, EntryPoint = "vkCreatePipelineCache")]
    public static partial int CreatePipelineCache(IntPtr device, ref VkPipelineCacheCreateInfo pCreateInfo, IntPtr pAllocator, out IntPtr pPipelineCache);

    [LibraryImport(VulkanLib, EntryPoint = "vkDestroyPipelineCache")]
    public static partial void DestroyPipelineCache(IntPtr device, IntPtr pipelineCache, IntPtr pAllocator);

    [LibraryImport(VulkanLib, EntryPoint = "vkCmdDispatchIndirect")]
    public static partial void CmdDispatchIndirect(IntPtr commandBuffer, IntPtr buffer, ulong offset);

    [LibraryImport(VulkanLib, EntryPoint = "vkEnumerateDeviceExtensionProperties")]
    public static partial int EnumerateDeviceExtensionProperties(IntPtr physicalDevice, IntPtr pLayerName, ref uint pPropertyCount, VkExtensionProperties* pProperties);

    public static int EnumerateDeviceExtensionProperties(IntPtr physicalDevice, IntPtr pLayerName, ref uint pPropertyCount, VkExtensionProperties[]? pProperties)
    {
        if (pProperties == null)
        {
            return EnumerateDeviceExtensionProperties(physicalDevice, pLayerName, ref pPropertyCount, (VkExtensionProperties*)null);
        }
        fixed (VkExtensionProperties* pExt = pProperties)
        {
            return EnumerateDeviceExtensionProperties(physicalDevice, pLayerName, ref pPropertyCount, pExt);
        }
    }

    [LibraryImport(VulkanLib, EntryPoint = "vkCmdPushConstants")]
    public static partial void CmdPushConstants(IntPtr commandBuffer, IntPtr layout, uint stageFlags, uint offset, uint size, IntPtr pValues);

    [LibraryImport(VulkanLib, EntryPoint = "vkCmdDispatch")]
    public static partial void CmdDispatch(IntPtr commandBuffer, uint groupCountX, uint groupCountY, uint groupCountZ);

    [LibraryImport(VulkanLib, EntryPoint = "vkCmdCopyBuffer")]
    public static partial void CmdCopyBuffer(IntPtr commandBuffer, IntPtr srcBuffer, IntPtr dstBuffer, uint regionCount, VkBufferCopy* pRegions);

    public static void CmdCopyBuffer(IntPtr commandBuffer, IntPtr srcBuffer, IntPtr dstBuffer, in VkBufferCopy region)
    {
        VkBufferCopy copy = region;
        CmdCopyBuffer(commandBuffer, srcBuffer, dstBuffer, 1, &copy);
    }

    [LibraryImport(VulkanLib, EntryPoint = "vkCmdPipelineBarrier")]
    public static partial void CmdPipelineBarrier(
        IntPtr commandBuffer,
        uint srcStageMask,
        uint dstStageMask,
        uint dependencyFlags,
        uint memoryBarrierCount,
        VkMemoryBarrier* pMemoryBarriers,
        uint bufferMemoryBarrierCount,
        IntPtr pBufferMemoryBarriers,
        uint imageMemoryBarrierCount,
        IntPtr pImageMemoryBarriers);

    [LibraryImport(VulkanLib, EntryPoint = "vkResetCommandBuffer")]
    public static partial int ResetCommandBuffer(IntPtr commandBuffer, uint flags);

    public static uint MakeVersion(uint major, uint minor, uint patch) => (major << 22) | (minor << 12) | patch;
    public static uint VersionMajor(uint version) => version >> 22;
    public static uint VersionMinor(uint version) => (version >> 12) & 0x3FF;
    public static uint VersionPatch(uint version) => version & 0xFFF;

    public static void Check(int res, string op)
    {
        if (res != VK_SUCCESS)
        {
            throw new InvalidOperationException($"Vulkan Error during '{op}': code {res}");
        }
    }

    public static void Check(int res, string op, string context)
    {
        if (res != VK_SUCCESS)
        {
            throw new InvalidOperationException($"Vulkan Error during '{op}({context})': code {res}");
        }
    }
}
