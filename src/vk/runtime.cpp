#include <vulkan/vulkan.h>
#include <cstring>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <mathurgy/vk/runtime.hpp>
#include "../gpu/shader_file.hpp"
#include "../gpu/heap_layout.hpp"
#include <type_traits>

namespace mathurgy::vk {
namespace {
void check(VkResult status, const char* operation) {
    if (status != VK_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": VkResult " + std::to_string(status));
}

struct instance {
    VkInstance handle{};
    uint32_t version{};
    instance() {
        check(vkEnumerateInstanceVersion(&version), "vkEnumerateInstanceVersion");
        if (version < VK_API_VERSION_1_3) throw std::runtime_error("Vulkan 1.3 loader required");
        version = std::min(version, VK_API_VERSION_1_4);
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "Mathurgy";
        app.apiVersion = version;
        VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        info.pApplicationInfo = &app;
        check(vkCreateInstance(&info, nullptr, &handle), "vkCreateInstance");
    }
    ~instance() { vkDestroyInstance(handle, nullptr); }
    instance(const instance&) = delete;

    std::vector<VkPhysicalDevice> adapters() const {
        uint32_t count{};
        check(vkEnumeratePhysicalDevices(handle, &count, nullptr), "vkEnumeratePhysicalDevices");
        std::vector<VkPhysicalDevice> devices(count);
        if (count != 0)
            check(vkEnumeratePhysicalDevices(handle, &count, devices.data()), "vkEnumeratePhysicalDevices");
        devices.resize(count);
        return devices;
    }
};


std::vector<VkCooperativeMatrixPropertiesKHR> matrix_configurations(VkInstance api, VkPhysicalDevice adapter) {
    const auto query = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
        vkGetInstanceProcAddr(api, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    if (!query) throw std::runtime_error("cooperative matrix property query unavailable");
    uint32_t count = 0;
    check(query(adapter, &count, nullptr), "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    std::vector<VkCooperativeMatrixPropertiesKHR> result(count,
        VkCooperativeMatrixPropertiesKHR{VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
    check(query(adapter, &count, result.data()), "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    result.resize(count);
    return result;
}

bool advertises_extension(VkPhysicalDevice adapter, const char* name) {
    uint32_t count = 0;
    check(vkEnumerateDeviceExtensionProperties(adapter, nullptr, &count, nullptr), "vkEnumerateDeviceExtensionProperties");
    std::vector<VkExtensionProperties> extensions(count);
    check(vkEnumerateDeviceExtensionProperties(adapter, nullptr, &count, extensions.data()), "vkEnumerateDeviceExtensionProperties");
    extensions.resize(count);
    return std::any_of(extensions.begin(), extensions.end(), [name](const auto& extension) {
        return std::strcmp(extension.extensionName, name) == 0;
    });
}

unsigned select_memory_type(const VkPhysicalDeviceMemoryProperties& properties,
                            uint32_t compatible_types, VkMemoryPropertyFlags flags,
                            std::optional<unsigned> requested, VkMemoryPropertyFlags preferred = 0) {
    const auto compatible = [&](uint32_t index) {
        return index < properties.memoryTypeCount &&
            (compatible_types & (1u << index)) &&
            (properties.memoryTypes[index].propertyFlags & flags) == flags;
    };
    uint32_t index = requested.value_or(properties.memoryTypeCount);
    if (!requested) {
        for (uint32_t i = 0; i < properties.memoryTypeCount; ++i) {
            if (!compatible(i)) continue;
            if (index == properties.memoryTypeCount) index = i;
            if ((properties.memoryTypes[i].propertyFlags & preferred) == preferred) {
                index = i;
                break;
            }
        }
    }
    if (!compatible(index))
        throw std::runtime_error("required buffer memory unavailable: property flags " +
            std::to_string(flags) + ", compatible memory type mask " +
            std::to_string(compatible_types) + ", selected index " +
            std::to_string(index));
    return index;
}

struct memory_block {
    VkDevice device;
    VkDeviceMemory memory{};
    explicit memory_block(VkDevice d) : device(d) {}
    ~memory_block() { if (memory) vkFreeMemory(device, memory, nullptr); }
    memory_block(const memory_block&) = delete;
};

struct allocation {
    VkDevice device;
    VkBuffer handle{};
    VkDeviceMemory memory{};
    std::shared_ptr<memory_block> heap;
    void* mapped{};
    uint32_t memory_type{};
    explicit allocation(VkDevice dev) : device(dev) {}
    ~allocation() {
        if (mapped) vkUnmapMemory(device, memory);
        if (handle) vkDestroyBuffer(device, handle, nullptr);
        if (memory) vkFreeMemory(device, memory, nullptr);
    }
    allocation(const allocation&) = delete;

    void create(VkDeviceSize size, VkBufferUsageFlags usage) {
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = size;
        info.usage = usage;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(device, &info, nullptr, &handle), "vkCreateBuffer");
    }

    VkMemoryRequirements requirements(VkMemoryDedicatedRequirements& dedicated) const {
        VkBufferMemoryRequirementsInfo2 info{VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2};
        info.buffer = handle;
        VkMemoryRequirements2 result{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
        result.pNext = &dedicated;
        vkGetBufferMemoryRequirements2(device, &info, &result);
        return result.memoryRequirements;
    }

    void allocate(const VkPhysicalDeviceMemoryProperties& properties, VkDeviceSize size,
                  VkBufferUsageFlags usage, VkMemoryPropertyFlags flags,
                  std::optional<unsigned> requested = std::nullopt,
                  VkMemoryPropertyFlags preferred = 0) {
        create(size, usage);
        VkMemoryDedicatedRequirements dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
        const auto requirements = this->requirements(dedicated);
        const auto index = select_memory_type(properties, requirements.memoryTypeBits, flags, requested, preferred);
        memory_type = index;
        VkMemoryAllocateInfo info_memory{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        info_memory.allocationSize = requirements.size;
        info_memory.memoryTypeIndex = index;
        VkMemoryDedicatedAllocateInfo dedicated_info{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        if (dedicated.requiresDedicatedAllocation) {
            dedicated_info.buffer = handle;
            info_memory.pNext = &dedicated_info;
        }
        check(vkAllocateMemory(device, &info_memory, nullptr, &memory), "vkAllocateMemory");
        check(vkBindBufferMemory(device, handle, memory, 0), "vkBindBufferMemory");
        if (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
            check(vkMapMemory(device, memory, 0, size, 0, &mapped), "vkMapMemory");
    }
};
constexpr VkBufferUsageFlags storage_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
constexpr VkMemoryPropertyFlags staging_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
}

struct buffer::implementation {
    allocation storage;
    std::size_t bytes;
    gpu::memory kind;
    gpu::buffer_usage usage;
    VkPipelineStageFlags2 writer_stage = 0, reader_stages = 0;
    VkAccessFlags2 writer_access = 0, reader_access = 0;
    std::uint64_t last_use = 0;
    bool host_mapped = false;

    implementation(VkDevice device, std::size_t size, gpu::memory type, gpu::buffer_usage purpose)
        : storage(device), bytes(size), kind(type), usage(purpose) {}

    void use(std::vector<VkBufferMemoryBarrier2>& barriers, std::uint64_t submission,
             std::uint64_t completed, std::uint64_t& visibility,
             VkPipelineStageFlags2 next_stage, VkAccessFlags2 next_access) {
        const auto previous_use = last_use;
        last_use = submission;
        constexpr VkAccessFlags2 writes = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        const bool writing = (next_access & writes) != 0;
        // A read/write binding does not itself make its writes visible to later readers.
        if (!writing && (reader_access & next_access) == next_access &&
            (reader_stages & next_stage) == next_stage)
            return;
        const auto source_access = writing ? writer_access | reader_access : writer_access;
        const auto source_stage = writing ? writer_stage | reader_stages : writer_stage;
        if (source_access && next_stage != VK_PIPELINE_STAGE_2_HOST_BIT && previous_use <= completed) {
            // Import completed device accesses through an already satisfied timeline wait.
            // The wait covers the batch and later submissions without serializing its dispatches.
            if (previous_use > visibility) visibility = completed;
        } else if (source_access) {
            VkBufferMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
            barrier.srcStageMask = source_stage;
            barrier.srcAccessMask = source_access;
            barrier.dstStageMask = next_stage;
            barrier.dstAccessMask = next_access;
            barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.buffer = storage.handle;
            barrier.size = VK_WHOLE_SIZE;
            barriers.push_back(barrier);
        }
        if (writing) {
            writer_stage = next_stage;
            writer_access = next_access;
            reader_stages = 0;
            reader_access = 0;
        } else {
            reader_stages |= next_stage;
            reader_access |= next_access;
        }
    }
};

buffer::buffer(std::unique_ptr<implementation> value) : impl(std::move(value)) {}
buffer::~buffer() = default;
buffer::buffer(buffer&&) noexcept = default;
buffer& buffer::operator=(buffer&&) noexcept = default;

void buffer::write(std::span<const std::byte> data) {
    if (impl->kind != gpu::memory::upload || data.size_bytes() != impl->bytes)
        throw std::invalid_argument("upload size or memory kind");
    std::memcpy(impl->storage.mapped, data.data(), data.size_bytes());
}
void buffer::read(std::span<std::byte> data) const {
    if (impl->kind != gpu::memory::readback || data.size_bytes() != impl->bytes)
        throw std::invalid_argument("readback size or memory kind");
    std::memcpy(data.data(), impl->storage.mapped, data.size_bytes());
}

std::byte* buffer::map_host(std::size_t offset, std::size_t bytes, gpu::host_access) {
    if (impl->kind != gpu::memory::host_visible || impl->host_mapped || !bytes ||
        offset > impl->bytes || bytes > impl->bytes - offset)
        throw std::invalid_argument("invalid host mapping");
    impl->host_mapped = true;
    return static_cast<std::byte*>(impl->storage.mapped) + offset;
}

void buffer::unmap_host(std::size_t, std::size_t, gpu::host_access) noexcept {
    impl->host_mapped = false;
}

std::size_t buffer::size() const noexcept { return impl->bytes; }
unsigned buffer::memory_type_index() const noexcept { return impl->storage.memory_type; }

struct pipeline::implementation {
    VkDevice owner{};
    gpu::bindings layout{};
    VkPipelineLayout pipeline_layout{};
    VkShaderModule module{};
    VkPipeline state{};
    ~implementation() {
        if (state) vkDestroyPipeline(owner, state, nullptr);
        if (module) vkDestroyShaderModule(owner, module, nullptr);
    }
};
pipeline::pipeline(std::unique_ptr<implementation> value) : impl(std::move(value)) {}
pipeline::~pipeline() = default;
pipeline::pipeline(pipeline&&) noexcept = default;
pipeline& pipeline::operator=(pipeline&&) noexcept = default;

struct device::implementation {
    instance api;
    VkDevice device{};
    VkQueue queue{};
    VkSemaphore timeline{};
    PFN_vkCmdPushDescriptorSetKHR push_descriptors{};
    PFN_vkSetGpaDeviceClockModeAMD set_clock_mode{};
    bool clock_override = false;
    VkPhysicalDeviceMemoryProperties memory_properties{};
    struct context {
        VkDevice device;
        VkCommandPool command_pool{};
        VkCommandBuffer commands{};
        VkQueryPool timestamps{};
        std::uint64_t submission = 0;
        unsigned timestamp_capacity = 0;
        unsigned timestamp_count = 0;
        unsigned next_timestamp = 2;

        explicit context(VkDevice d) : device(d) {}
        ~context() {
            if (timestamps) vkDestroyQueryPool(device, timestamps, nullptr);
            if (command_pool) vkDestroyCommandPool(device, command_pool, nullptr);
        }
    };
    std::vector<std::unique_ptr<context>> contexts;
    context* active = nullptr;
    std::uint64_t submitted = 0;
    mutable std::uint64_t completed = 0;
    std::uint64_t visible = 0, recording_visibility = 0;
    uint32_t timestamp_bits{};
    float timestamp_period{};
    VkDeviceSize storage_limit{}, storage_offset_alignment{};
    unsigned binding_limit{}, parameter_limit{};
    std::vector<VkBufferMemoryBarrier2> barriers;
    std::vector<buffer::implementation*> readbacks;

    void validate_compute_buffer(const buffer* b) const {
        if (!b || b->impl->storage.device != device ||
            (b->impl->kind != gpu::memory::device &&
             (b->impl->kind != gpu::memory::host_visible || b->impl->host_mapped)))
            throw std::invalid_argument("invalid compute buffer");
    }

    void validate_copy_source(const buffer* b) const {
        if (!b || b->impl->storage.device != device ||
            b->impl->kind == gpu::memory::readback || b->impl->host_mapped)
            throw std::invalid_argument("invalid copy source");
    }

    void use(buffer::implementation& storage, VkPipelineStageFlags2 stage, VkAccessFlags2 access) {
        storage.use(barriers, submitted + 1, completed, recording_visibility, stage, access);
    }

    void flush_barriers() {
        if (barriers.empty()) return;
        VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.bufferMemoryBarrierCount = static_cast<uint32_t>(barriers.size());
        dependency.pBufferMemoryBarriers = barriers.data();
        vkCmdPipelineBarrier2(active->commands, &dependency);
        barriers.clear();
    }
    bool recording = false;
    struct native_layout {
        VkDevice owner;
        unsigned count, words;
        VkDescriptorSetLayout descriptors{};
        VkPipelineLayout layout{};
        native_layout(VkDevice device, unsigned bindings, unsigned parameters)
            : owner(device), count(bindings), words(parameters) {}
        ~native_layout() {
            if (layout) vkDestroyPipelineLayout(owner, layout, nullptr);
            if (descriptors) vkDestroyDescriptorSetLayout(owner, descriptors, nullptr);
        }
    };
    std::vector<std::unique_ptr<native_layout>> layouts;
    VkPipeline bound_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout bound_layout = VK_NULL_HANDLE;
    std::vector<VkDescriptorBufferInfo> bound_buffers;
    std::vector<VkWriteDescriptorSet> changed_bindings;
    bool cooperative = false;
    bool subgroup_arithmetic = false;
    unsigned subgroup_min = 0, subgroup_max = 0;
    wide_arithmetic wide{};

    ~implementation() {
        if (!device) return;
        if (submitted > completed) vkDeviceWaitIdle(device);
        if (clock_override) {
            VkGpaDeviceClockModeInfoAMD mode{VK_STRUCTURE_TYPE_GPA_DEVICE_CLOCK_MODE_INFO_AMD};
            mode.clockMode = VK_GPA_DEVICE_CLOCK_MODE_DEFAULT_AMD;
            if (set_clock_mode(device, &mode) != VK_SUCCESS)
                std::cerr << "Failed to restore default Vulkan clocks\n";
        }
        contexts.clear();
        layouts.clear();
        if (timeline) vkDestroySemaphore(device, timeline, nullptr);
        vkDestroyDevice(device, nullptr);
    }

    void initialize(unsigned index, unsigned in_flight, matrix_arithmetic matrix, wide_arithmetic requested,
                    shader_memory memory_model, std::optional<unsigned> queue_family, bool clock_control) {
        wide = requested;
        cooperative = matrix != matrix_arithmetic::none;
        if (!in_flight) throw std::invalid_argument("invalid recording context count");
        const auto adapter = api.adapters().at(index);
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(adapter, &props);
        if (props.apiVersion < VK_API_VERSION_1_3) throw std::runtime_error("Vulkan 1.3 required");
        const bool core_push = std::min(api.version, props.apiVersion) >= VK_API_VERSION_1_4;
        if (!core_push && !advertises_extension(adapter, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME))
            throw std::runtime_error("VK_KHR_push_descriptor required on Vulkan 1.3");
        VkPhysicalDevicePushDescriptorPropertiesKHR push_limits{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR};
        VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        VkPhysicalDeviceSubgroupProperties subgroup{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceVulkan13Properties limits13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
        subgroup.pNext = &limits13;
        push_limits.pNext = &subgroup;
        properties.pNext = &push_limits;
        vkGetPhysicalDeviceProperties2(adapter, &properties);
        constexpr auto subgroup_ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
        subgroup_arithmetic = (subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                              (subgroup.supportedOperations & subgroup_ops) == subgroup_ops;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) throw std::runtime_error("physical adapter required");
        std::cout << "Vulkan adapter: " << props.deviceName << ", vendor " << props.vendorID
                  << ", device " << props.deviceID << ", driver " << props.driverVersion
                  << ", push descriptors: " << (core_push ? "core" : "KHR") << '\n';
        vkGetPhysicalDeviceMemoryProperties(adapter, &memory_properties);
        storage_limit = props.limits.maxStorageBufferRange;
        parameter_limit = props.limits.maxPushConstantsSize / sizeof(std::uint32_t);
        storage_offset_alignment = props.limits.minStorageBufferOffsetAlignment;
        binding_limit = std::min({props.limits.maxPerStageDescriptorStorageBuffers,
                                  props.limits.maxDescriptorSetStorageBuffers,
                                  props.limits.maxPerStageResources, push_limits.maxPushDescriptors});
        barriers.reserve(std::max<std::size_t>(2, std::size_t(binding_limit) + 1));
        bound_buffers.resize(binding_limit);
        changed_bindings.reserve(binding_limit);
        uint32_t count{};
        vkGetPhysicalDeviceQueueFamilyProperties(adapter, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(adapter, &count, families.data());
        uint32_t family = 0;
        if (queue_family) {
            family = *queue_family;
            if (family >= count || !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT) ||
                families[family].queueCount == 0)
                throw std::invalid_argument("requested queue family does not support compute");
        } else {
            const auto rank = [](const VkQueueFamilyProperties& candidate) {
                return std::pair{candidate.timestampValidBits != 0,
                                 !(candidate.queueFlags & VK_QUEUE_GRAPHICS_BIT)};
            };
            family = count;
            for (uint32_t i = 0; i < count; ++i) {
                if (!(families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) || !families[i].queueCount)
                    continue;
                if (family == count || rank(families[i]) > rank(families[family]))
                    family = i;
            }
            if (family == count) throw std::runtime_error("compute queue unavailable");
        }
        std::cout << "Vulkan queue family: " << family << ", flags " << families[family].queueFlags
                  << ", timestamp bits " << families[family].timestampValidBits << '\n';
        timestamp_bits = families[family].timestampValidBits;
        timestamp_period = props.limits.timestampPeriod;
        const float priority = 1.f;
        VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queue_info.queueFamilyIndex = family;
        queue_info.queueCount = 1;
        queue_info.pQueuePriorities = &priority;
        VkDeviceCreateInfo info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        info.queueCreateInfoCount = 1;
        info.pQueueCreateInfos = &queue_info;
        VkPhysicalDeviceFeatures enabled{};
        if (wide.int64 || wide.fp64) {
            VkPhysicalDeviceFeatures available{};
            vkGetPhysicalDeviceFeatures(adapter, &available);
            if ((wide.int64 && !available.shaderInt64) || (wide.fp64 && !available.shaderFloat64))
                throw std::runtime_error("requested wide shader arithmetic unavailable");
            enabled.shaderInt64 = wide.int64;
            enabled.shaderFloat64 = wide.fp64;
        }
        info.pEnabledFeatures = &enabled;
        VkPhysicalDeviceVulkan14Features enabled14{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES};
        enabled14.pushDescriptor = VK_TRUE;
        std::vector<const char*> extensions;
        if (!core_push) extensions.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
        VkPhysicalDeviceVulkan11Features enabled11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        VkPhysicalDeviceVulkan12Features enabled12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceVulkan13Features enabled13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        enabled12.timelineSemaphore = VK_TRUE;
        enabled13.synchronization2 = VK_TRUE;
        VkPhysicalDeviceVulkan13Features subgroup_features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceFeatures2 available_features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        available_features.pNext = &subgroup_features;
        vkGetPhysicalDeviceFeatures2(adapter, &available_features);
        if (subgroup_features.subgroupSizeControl && subgroup_features.computeFullSubgroups &&
            (limits13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT)) {
            enabled13.subgroupSizeControl = VK_TRUE;
            enabled13.computeFullSubgroups = VK_TRUE;
            subgroup_min = limits13.minSubgroupSize;
            subgroup_max = limits13.maxSubgroupSize;
        }
        if (memory_model == shader_memory::device_scope) {
            VkPhysicalDeviceVulkan12Features available12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
            VkPhysicalDeviceFeatures2 available{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            available.pNext = &available12;
            vkGetPhysicalDeviceFeatures2(adapter, &available);
            if (!available12.vulkanMemoryModel || !available12.vulkanMemoryModelDeviceScope)
                throw std::runtime_error("device-scope shader memory model unavailable");
            enabled12.vulkanMemoryModel = VK_TRUE;
            enabled12.vulkanMemoryModelDeviceScope = VK_TRUE;
        }
        enabled12.pNext = &enabled13;
        info.pNext = core_push ? static_cast<const void*>(&enabled14) : &enabled12;
        if (core_push) enabled14.pNext = &enabled12;
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR enabled_matrix{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        if (cooperative) {
            const bool fp16 = matrix == matrix_arithmetic::fp16;
            if (!advertises_extension(adapter, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) throw std::runtime_error("KHR cooperative matrix unavailable");
            VkPhysicalDeviceVulkan11Features available11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
            VkPhysicalDeviceVulkan12Features available12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
            VkPhysicalDeviceVulkan13Features available13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
            VkPhysicalDeviceCooperativeMatrixFeaturesKHR available_matrix{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
            VkPhysicalDeviceFeatures2 available{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            available.pNext = &available11;
            available11.pNext = &available12;
            available12.pNext = &available13;
            available13.pNext = &available_matrix;
            vkGetPhysicalDeviceFeatures2(adapter, &available);
            VkPhysicalDeviceCooperativeMatrixPropertiesKHR matrix_limits{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR};
            VkPhysicalDeviceProperties2 limits{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            limits.pNext = &matrix_limits;
            vkGetPhysicalDeviceProperties2(adapter, &limits);
            if ((fp16 ? (!available11.storageBuffer16BitAccess || !available12.shaderFloat16)
                      : (!available12.storageBuffer8BitAccess || !available12.shaderInt8)) ||
                !available12.vulkanMemoryModel || !available_matrix.cooperativeMatrix ||
                !(matrix_limits.cooperativeMatrixSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
                subgroup_min > 32 || subgroup_max < 32)
                throw std::runtime_error("cooperative matrix execution prerequisites unavailable");
            const auto configurations = matrix_configurations(api.handle, adapter);
            const auto operand = fp16 ? VK_COMPONENT_TYPE_FLOAT16_KHR : VK_COMPONENT_TYPE_SINT8_KHR;
            const auto accumulator = fp16 ? VK_COMPONENT_TYPE_FLOAT32_KHR : VK_COMPONENT_TYPE_SINT32_KHR;
            const bool supported = std::any_of(configurations.begin(), configurations.end(), [=](const auto& c) {
                return c.MSize == 16 && c.NSize == 16 && c.KSize == 16 &&
                    c.AType == operand && c.BType == operand &&
                    c.CType == accumulator && c.ResultType == accumulator &&
                    c.scope == VK_SCOPE_SUBGROUP_KHR && !c.saturatingAccumulation;
            });
            if (!supported) throw std::runtime_error("requested cooperative matrix configuration unavailable");
            if (fp16) {
                enabled11.storageBuffer16BitAccess = VK_TRUE;
                enabled12.shaderFloat16 = VK_TRUE;
            } else {
                enabled12.storageBuffer8BitAccess = VK_TRUE;
                enabled12.shaderInt8 = VK_TRUE;
            }
            enabled12.vulkanMemoryModel = VK_TRUE;
            enabled_matrix.cooperativeMatrix = VK_TRUE;
            enabled11.pNext = &enabled12;
            enabled12.pNext = &enabled13;
            enabled13.pNext = &enabled_matrix;
            if (core_push) enabled14.pNext = &enabled11;
            else info.pNext = &enabled11;
            extensions.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        }
        VkPhysicalDeviceGpaFeaturesAMD gpa{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GPA_FEATURES_AMD};
        if (clock_control) {
            if (!advertises_extension(adapter, VK_AMD_GPA_INTERFACE_EXTENSION_NAME))
                throw std::runtime_error("GPA clock control unavailable");
            VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            query.pNext = &gpa;
            vkGetPhysicalDeviceFeatures2(adapter, &query);
            if (!gpa.clockModes) throw std::runtime_error("GPA clock modes unavailable");
            gpa = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GPA_FEATURES_AMD};
            gpa.clockModes = VK_TRUE;
            gpa.pNext = const_cast<void*>(info.pNext);
            info.pNext = &gpa;
            extensions.push_back(VK_AMD_GPA_INTERFACE_EXTENSION_NAME);
        }
        info.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
        info.ppEnabledExtensionNames = extensions.data();
        check(vkCreateDevice(adapter, &info, nullptr, &device), "vkCreateDevice");
        if (clock_control) {
            set_clock_mode = reinterpret_cast<PFN_vkSetGpaDeviceClockModeAMD>(
                vkGetDeviceProcAddr(device, "vkSetGpaDeviceClockModeAMD"));
            if (!set_clock_mode) throw std::runtime_error("GPA clock command unavailable");
        }
        push_descriptors = reinterpret_cast<PFN_vkCmdPushDescriptorSetKHR>(vkGetDeviceProcAddr(device,
            core_push ? "vkCmdPushDescriptorSet" : "vkCmdPushDescriptorSetKHR"));
        if (!push_descriptors) throw std::runtime_error("push descriptor command unavailable");
        vkGetDeviceQueue(device, family, 0, &queue);
        VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        semaphore.pNext = &type;
        check(vkCreateSemaphore(device, &semaphore, nullptr, &timeline), "vkCreateSemaphore");

        contexts.reserve(in_flight);
        for (unsigned i = 0; i < in_flight; ++i) {
            auto ctx = std::make_unique<context>(device);
            VkCommandPoolCreateInfo commands_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            commands_info.queueFamilyIndex = family;
            check(vkCreateCommandPool(device, &commands_info, nullptr, &ctx->command_pool), "vkCreateCommandPool");
            VkCommandBufferAllocateInfo alloc_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            alloc_info.commandPool = ctx->command_pool;
            alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            alloc_info.commandBufferCount = 1;
            check(vkAllocateCommandBuffers(device, &alloc_info, &ctx->commands), "vkAllocateCommandBuffers");
            contexts.push_back(std::move(ctx));
        }
    }
    void require_recording() const {
        if (!recording) throw std::logic_error("no active recording");
    }
};

void list_adapters() {
    const instance api;
    const auto adapters = api.adapters();
    for (std::size_t i = 0; i < adapters.size(); ++i) {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(adapters[i], &properties);
        std::cout << i << ": " << properties.deviceName
                  << (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU ? " (software)" : "") << '\n';
    }
}

void report_capabilities(unsigned index) {
    const instance api;
    const auto adapter = api.adapters().at(index);
    VkPhysicalDeviceSubgroupProperties subgroup{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceVulkan13Properties properties13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
    properties13.pNext = &subgroup;
    VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    properties.pNext = &properties13;
    vkGetPhysicalDeviceProperties2(adapter, &properties);
    if (properties.properties.apiVersion < VK_API_VERSION_1_3) throw std::runtime_error("Vulkan 1.3 required");
    if (properties.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) throw std::runtime_error("physical adapter required");
    VkPhysicalDeviceVulkan11Features features11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features features12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features features13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    features.pNext = &features11;
    features11.pNext = &features12;
    features12.pNext = &features13;
    vkGetPhysicalDeviceFeatures2(adapter, &features);
    const auto version = properties.properties.apiVersion;
    std::cout << "Vulkan capabilities: " << properties.properties.deviceName << '\n'
              << "Device API: " << VK_API_VERSION_MAJOR(version) << '.' << VK_API_VERSION_MINOR(version)
              << '.' << VK_API_VERSION_PATCH(version)
              << ", push descriptors core: " << (std::min(api.version, version) >= VK_API_VERSION_1_4)
              << ", KHR: " << advertises_extension(adapter, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) << '\n'
              << "FP64: " << features.features.shaderFloat64 << ", int64: " << features.features.shaderInt64
              << ", FP16: " << features12.shaderFloat16 << ", int8: " << features12.shaderInt8
              << ", 16-bit storage: " << features11.storageBuffer16BitAccess << '\n'
              << "Subgroup size: " << subgroup.subgroupSize << ", arithmetic: "
              << bool(subgroup.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT)
              << ", compute: " << bool(subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT)
              << ", size control: " << features13.subgroupSizeControl
              << ", range: " << properties13.minSubgroupSize << "-" << properties13.maxSubgroupSize << '\n';

    uint32_t family_count{};
    vkGetPhysicalDeviceQueueFamilyProperties(adapter, &family_count, nullptr);
    std::vector<VkQueueFamilyProperties> families(family_count);
    vkGetPhysicalDeviceQueueFamilyProperties(adapter, &family_count, families.data());
    for (uint32_t i = 0; i < family_count; ++i) {
        const auto& family = families[i];
        std::cout << "Queue family " << i << ", count " << family.queueCount
                  << ", graphics " << bool(family.queueFlags & VK_QUEUE_GRAPHICS_BIT)
                  << ", compute " << bool(family.queueFlags & VK_QUEUE_COMPUTE_BIT)
                  << ", transfer " << bool(family.queueFlags & VK_QUEUE_TRANSFER_BIT)
                  << ", timestamp bits " << family.timestampValidBits << '\n';
    }
    VkPhysicalDeviceMemoryProperties memory{};
    vkGetPhysicalDeviceMemoryProperties(adapter, &memory);
    for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
        const auto& type = memory.memoryTypes[i];
        const auto flags = type.propertyFlags;
        std::cout << "Memory type " << i << ", heap " << type.heapIndex
                  << ", flags " << flags
                  << ", device-local " << bool(flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                  << ", host-visible " << bool(flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
                  << ", host-coherent " << bool(flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                  << ", host-cached " << bool(flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) << '\n';
    }

    const bool gpa = advertises_extension(adapter, VK_AMD_GPA_INTERFACE_EXTENSION_NAME);
    std::cout << "VK_AMD_gpa_interface advertised: " << gpa << '\n';
    if (gpa) {
        VkPhysicalDeviceGpaFeaturesAMD gpa_features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GPA_FEATURES_AMD};
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        query.pNext = &gpa_features;
        vkGetPhysicalDeviceFeatures2(adapter, &query);
        std::cout << "GPA clock modes: " << gpa_features.clockModes << '\n';
    }

    const bool bfloat16 = advertises_extension(adapter, VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
    std::cout << "VK_KHR_shader_bfloat16 advertised: " << bfloat16 << '\n';
    if (bfloat16) {
        VkPhysicalDeviceShaderBfloat16FeaturesKHR bf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR};
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        query.pNext = &bf;
        vkGetPhysicalDeviceFeatures2(adapter, &query);
        std::cout << "BF16 shader type: " << bf.shaderBFloat16Type
                  << ", dot product: " << bf.shaderBFloat16DotProduct
                  << ", cooperative matrix: " << bf.shaderBFloat16CooperativeMatrix << '\n';
    }
    const bool advertised = advertises_extension(adapter, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    std::cout << "VK_KHR_cooperative_matrix advertised: " << advertised << '\n';
    if (!advertised) return;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix_features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceFeatures2 matrix_query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    matrix_query.pNext = &matrix_features;
    vkGetPhysicalDeviceFeatures2(adapter, &matrix_query);
    VkPhysicalDeviceCooperativeMatrixPropertiesKHR matrix_properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR};
    VkPhysicalDeviceProperties2 matrix_properties_query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    matrix_properties_query.pNext = &matrix_properties;
    vkGetPhysicalDeviceProperties2(adapter, &matrix_properties_query);
    std::cout << "Cooperative matrix feature: " << matrix_features.cooperativeMatrix
              << ", compute stage: " << bool(matrix_properties.cooperativeMatrixSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) << '\n';
    if (!matrix_features.cooperativeMatrix) return;
    const auto configurations = matrix_configurations(api.handle, adapter);
    const auto type = [](VkComponentTypeKHR value) -> std::string {
        switch (value) {
        case VK_COMPONENT_TYPE_FLOAT16_KHR: return "FP16";
        case VK_COMPONENT_TYPE_BFLOAT16_KHR: return "BF16";
        case VK_COMPONENT_TYPE_FLOAT32_KHR: return "FP32";
        case VK_COMPONENT_TYPE_FLOAT64_KHR: return "FP64";
        case VK_COMPONENT_TYPE_SINT8_KHR: return "INT8";
        case VK_COMPONENT_TYPE_UINT8_KHR: return "UINT8";
        case VK_COMPONENT_TYPE_SINT32_KHR: return "INT32";
        case VK_COMPONENT_TYPE_UINT32_KHR: return "UINT32";
        default: return std::to_string(static_cast<unsigned>(value));
        }
    };
    std::cout << "Cooperative matrix configurations: " << configurations.size() << '\n';
    for (const auto& c : configurations)
        std::cout << "Matrix M/N/K " << c.MSize << "/" << c.NSize << "/" << c.KSize
                  << ", A/B/C/result " << type(c.AType) << "/" << type(c.BType) << "/"
                  << type(c.CType) << "/" << type(c.ResultType)
                  << ", scope " << (c.scope == VK_SCOPE_SUBGROUP_KHR ? "subgroup" : std::to_string(static_cast<unsigned>(c.scope)))
                  << ", saturating " << c.saturatingAccumulation << '\n';
}

device::device(unsigned adapter, unsigned in_flight, matrix_arithmetic matrix, wide_arithmetic wide,
               shader_memory memory_model, std::optional<unsigned> queue_family, bool clock_control)
    : impl(std::make_unique<implementation>()) {
    impl->initialize(adapter, in_flight, matrix, wide, memory_model, queue_family, clock_control);
}
device::~device() = default;

void device::set_clock_policy(clock_policy policy) {
    if (!impl->set_clock_mode || impl->recording || impl->submitted != impl->completed)
        throw std::logic_error("clock control requires enabled feature and completed work");
    VkGpaDeviceClockModeInfoAMD mode{VK_STRUCTURE_TYPE_GPA_DEVICE_CLOCK_MODE_INFO_AMD};
    const char* name;
    switch (policy) {
    case clock_policy::default_mode: mode.clockMode = VK_GPA_DEVICE_CLOCK_MODE_DEFAULT_AMD; name = "default"; break;
    case clock_policy::profiling: mode.clockMode = VK_GPA_DEVICE_CLOCK_MODE_PROFILING_AMD; name = "profiling"; break;
    case clock_policy::peak: mode.clockMode = VK_GPA_DEVICE_CLOCK_MODE_PEAK_AMD; name = "peak"; break;
    default: throw std::invalid_argument("invalid clock policy");
    }
    check(impl->set_clock_mode(impl->device, &mode), "vkSetGpaDeviceClockModeAMD");
    impl->clock_override = policy != clock_policy::default_mode;
    mode.clockMode = VK_GPA_DEVICE_CLOCK_MODE_QUERY_AMD;
    check(impl->set_clock_mode(impl->device, &mode), "GPA clock query");
    std::cerr << "GPA clock policy: " << name
              << ", engine/peak: " << mode.engineClockRatioToPeak
              << ", memory/peak: " << mode.memoryClockRatioToPeak << '\n';
}

buffer device::allocate(std::size_t bytes, gpu::memory kind, gpu::buffer_usage purpose,
                        std::optional<unsigned> memory_type) {
    if (!bytes || bytes % 4) throw std::invalid_argument("invalid buffer size");
    if (purpose == gpu::buffer_usage::indirect && (kind != gpu::memory::device || bytes != sizeof(gpu::groups)))
        throw std::invalid_argument("invalid indirect argument allocation");
    auto result = std::make_unique<buffer::implementation>(impl->device, bytes, kind, purpose);
    VkBufferUsageFlags usage = storage_usage;
    VkMemoryPropertyFlags flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    if (kind == gpu::memory::upload) {
        usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        flags = staging_flags;
    } else if (kind == gpu::memory::readback) {
        usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        flags = staging_flags;
    } else if (kind == gpu::memory::host_visible) {
        flags = staging_flags;
    }
    if (purpose == gpu::buffer_usage::indirect) usage |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    const VkMemoryPropertyFlags preferred = kind == gpu::memory::readback || kind == gpu::memory::host_visible ?
        VK_MEMORY_PROPERTY_HOST_CACHED_BIT : 0;
    result->storage.allocate(impl->memory_properties, bytes, usage, flags, memory_type, preferred);
    return buffer(std::move(result));
}

std::vector<buffer> device::allocate_group(std::span<const std::size_t> sizes,
                                           std::optional<unsigned> memory_type) {
    if (sizes.empty()) return {};
    std::vector<buffer> result;
    std::vector<VkDeviceSize> offsets;
    result.reserve(sizes.size());
    offsets.reserve(sizes.size());
    std::uint64_t end = 0;
    uint32_t compatible = UINT32_MAX;
    for (const auto bytes : sizes) {
        if (!bytes || bytes % 4) throw std::invalid_argument("invalid buffer size");
        auto value = std::make_unique<buffer::implementation>(impl->device, bytes,
            gpu::memory::device, gpu::buffer_usage::storage);
        value->storage.create(bytes, storage_usage);
        VkMemoryDedicatedRequirements dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
        const auto req = value->storage.requirements(dedicated);
        if (dedicated.requiresDedicatedAllocation)
            throw std::runtime_error("buffer requires a dedicated allocation");
        compatible &= req.memoryTypeBits;
        offsets.push_back(gpu::detail::place_resource(end, req.size, req.alignment));
        result.push_back(buffer(std::move(value)));
    }
    const auto index = select_memory_type(impl->memory_properties, compatible,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, memory_type);
    auto heap = std::make_shared<memory_block>(impl->device);
    VkMemoryAllocateInfo info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    info.allocationSize = end;
    info.memoryTypeIndex = index;
    check(vkAllocateMemory(impl->device, &info, nullptr, &heap->memory), "vkAllocateMemory group");
    for (std::size_t i = 0; i < result.size(); ++i) {
        auto& storage = result[i].impl->storage;
        storage.heap = heap;
        storage.memory_type = index;
        check(vkBindBufferMemory(impl->device, storage.handle, heap->memory, offsets[i]), "vkBindBufferMemory group");
    }
    return result;
}

pipeline device::create_pipeline(std::span<const char> shader, gpu::bindings layout, unsigned subgroup_size) {
    if (subgroup_size && !supports_subgroup_size(subgroup_size))
        throw std::invalid_argument("requested full subgroup size not enabled");
    if (!layout.parameter_words || layout.parameter_words > impl->parameter_limit)
        throw std::invalid_argument("invalid push constant count");
    if (!layout.writes || layout.reads > impl->binding_limit ||
        layout.writes > impl->binding_limit - layout.reads)
        throw std::invalid_argument("storage binding count exceeds limit");
    auto result = std::make_unique<pipeline::implementation>();
    result->owner = impl->device;
    result->layout = layout;
    const unsigned count = layout.reads + layout.writes;
    auto found = std::find_if(impl->layouts.begin(),impl->layouts.end(),[&](const auto& entry) {
        return entry->count == count && entry->words == layout.parameter_words;
    });
    if (found == impl->layouts.end()) {
        auto entry = std::make_unique<implementation::native_layout>(impl->device, count, layout.parameter_words);
        std::vector<VkDescriptorSetLayoutBinding> bindings(count);
        for (unsigned i = 0; i < count; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        layout_info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        layout_info.bindingCount = count;
        layout_info.pBindings = bindings.data();
        check(vkCreateDescriptorSetLayout(impl->device, &layout_info, nullptr, &entry->descriptors), "vkCreateDescriptorSetLayout");
        VkPipelineLayoutCreateInfo pipeline_layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pipeline_layout_info.setLayoutCount = 1;
        pipeline_layout_info.pSetLayouts = &entry->descriptors;
        const VkPushConstantRange parameters{VK_SHADER_STAGE_COMPUTE_BIT, 0, layout.parameter_words * static_cast<std::uint32_t>(sizeof(std::uint32_t))};
        pipeline_layout_info.pushConstantRangeCount = 1;
        pipeline_layout_info.pPushConstantRanges = &parameters;
        check(vkCreatePipelineLayout(impl->device, &pipeline_layout_info, nullptr, &entry->layout), "vkCreatePipelineLayout");
        result->pipeline_layout = entry->layout;
        impl->layouts.push_back(std::move(entry));
    } else result->pipeline_layout = (*found)->layout;
    if (shader.empty() || shader.size() % sizeof(uint32_t) != 0) throw std::runtime_error("invalid SPIR-V size");
    std::vector<uint32_t> words(shader.size() / sizeof(uint32_t));
    std::memcpy(words.data(), shader.data(), shader.size());
    VkShaderModuleCreateInfo shader_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    shader_info.codeSize = shader.size();
    shader_info.pCode = words.data();
    check(vkCreateShaderModule(impl->device, &shader_info, nullptr, &result->module), "vkCreateShaderModule");
    VkComputePipelineCreateInfo pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipeline_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline_info.stage.module = result->module;
    pipeline_info.stage.pName = "main";
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    if (subgroup_size) {
        subgroup.requiredSubgroupSize = subgroup_size;
        pipeline_info.stage.pNext = &subgroup;
        pipeline_info.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    }
    pipeline_info.layout = result->pipeline_layout;
    check(vkCreateComputePipelines(impl->device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &result->state),
          "vkCreateComputePipelines");
    vkDestroyShaderModule(impl->device, result->module, nullptr);
    result->module = VK_NULL_HANDLE;
    return pipeline(std::move(result));
}

pipeline device::create_pipeline(gpu::kernel id, const std::filesystem::path& shaders) {
    const auto spec = gpu::specification(id);
    if (spec.family == gpu::kernel_family::subgroup && !supports_subgroup_arithmetic())
        throw std::invalid_argument("kernel requires subgroup arithmetic");
    if (spec.family == gpu::kernel_family::dxil)
        throw std::invalid_argument("kernel unavailable on Vulkan");
    if (((id == gpu::kernel::gemm_significand_int64 || id == gpu::kernel::gemm_significand_int64_blocked ||
          id == gpu::kernel::gemm_significand53_int64) && !impl->wide.int64) ||
        (id == gpu::kernel::gemm_significand_fp64 && (!impl->wide.int64 || !impl->wide.fp64)) ||
        ((id == gpu::kernel::gemm_fp64 || id == gpu::kernel::complex_gemm_fp64 ||
          id == gpu::kernel::spd_residual_fp64 || id == gpu::kernel::refinement_update_fp64) && !impl->wide.fp64))
        throw std::invalid_argument("kernel requires enabled wide shader arithmetic");
    const auto code = gpu::detail::read_shader(shaders / (std::string(spec.name) + ".spv"));
    return create_pipeline(code, spec.layout, spec.subgroup_size);
}

bool device::try_begin(bool timed) {
    return try_begin_timestamps(timed ? 2u : 0u);
}

bool device::try_begin_timestamps(unsigned count) {
    if (impl->recording) throw std::logic_error("recording already active");
    // Submission order assigns contexts cyclically; the next context is the oldest.
    auto& ctx = *impl->contexts[impl->submitted % impl->contexts.size()];
    if (ctx.submission && !ready(ctx.submission)) return false;
    impl->active = &ctx;
    if (count > ctx.timestamp_capacity) {
        if (!impl->timestamp_bits || !(impl->timestamp_period > 0))
            throw std::runtime_error("queue timestamps unavailable");
        VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        info.queryCount = count;
        if (ctx.timestamps) vkDestroyQueryPool(impl->device, ctx.timestamps, nullptr);
        ctx.timestamps = VK_NULL_HANDLE;
        check(vkCreateQueryPool(impl->device, &info, nullptr, &ctx.timestamps), "vkCreateQueryPool");
        ctx.timestamp_capacity = count;
    }
    check(vkResetCommandPool(impl->device, impl->active->command_pool, 0), "vkResetCommandPool");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(impl->active->commands, &begin), "vkBeginCommandBuffer");
    impl->bound_pipeline = VK_NULL_HANDLE;
    impl->bound_layout = VK_NULL_HANDLE;
    impl->recording_visibility = impl->visible;
    impl->recording = true;
    ctx.timestamp_count = count;
    ctx.next_timestamp = 2;
    if (count) {
        vkCmdResetQueryPool(ctx.commands, ctx.timestamps, 0, count);
        vkCmdWriteTimestamp2(ctx.commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, ctx.timestamps, 0);
    }
    return true;
}

void device::begin(bool timed) {
    if (!try_begin(timed)) throw std::logic_error("all recording contexts are in flight");
}

double device::elapsed_ms() const {
    if (impl->recording || !impl->active || !impl->active->timestamp_count || !ready(impl->active->submission))
        throw std::logic_error("no completed timed batch");
    uint64_t values[2]{};
    check(vkGetQueryPoolResults(impl->device, impl->active->timestamps, 0, 2, sizeof(values), values,
                                sizeof(uint64_t), VK_QUERY_RESULT_64_BIT), "vkGetQueryPoolResults");
    uint64_t ticks = values[1] - values[0];
    if (impl->timestamp_bits < 64)
        ticks &= (uint64_t{1} << impl->timestamp_bits) - 1;
    return double(ticks) * impl->timestamp_period / 1e6;
}

void device::begin_trace(unsigned checkpoints) {
    if (!checkpoints || checkpoints > UINT32_MAX - 2u)
        throw std::invalid_argument("invalid timestamp checkpoint count");
    if (!try_begin_timestamps(checkpoints + 2u))
        throw std::logic_error("all recording contexts are in flight");
}

void device::mark_timestamp() {
    impl->require_recording();
    auto& ctx = *impl->active;
    if (ctx.next_timestamp >= ctx.timestamp_count)
        throw std::logic_error("timestamp checkpoint capacity exhausted");
    vkCmdWriteTimestamp2(ctx.commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, ctx.timestamps, ctx.next_timestamp++);
}

std::vector<double> device::trace_intervals_ms() const {
    if (impl->recording || !impl->active || impl->active->timestamp_count <= 2 ||
        !ready(impl->active->submission))
        throw std::logic_error("no completed timestamp trace");
    const auto& ctx = *impl->active;
    std::vector<uint64_t> values(ctx.timestamp_count);
    check(vkGetQueryPoolResults(impl->device, ctx.timestamps, 0, ctx.timestamp_count,
                                values.size() * sizeof(uint64_t), values.data(), sizeof(uint64_t),
                                VK_QUERY_RESULT_64_BIT), "vkGetQueryPoolResults trace");
    // Slots zero and one retain the ordinary batch endpoints.
    std::vector<double> intervals;
    intervals.reserve(values.size() - 1);
    auto previous = values[0];
    for (std::size_t i = 2; i <= values.size(); ++i) {
        const auto next = values[i == values.size() ? 1u : i];
        auto ticks = next - previous;
        if (impl->timestamp_bits < 64)
            ticks &= (uint64_t{1} << impl->timestamp_bits) - 1;
        intervals.push_back(double(ticks) * impl->timestamp_period / 1e6);
        previous = next;
    }
    return intervals;
}

bool device::supports_subgroup_arithmetic() const noexcept { return impl->subgroup_arithmetic; }
bool device::supports_subgroup_size(unsigned size) const noexcept {
    return size && !(size & (size - 1)) && size >= impl->subgroup_min && size <= impl->subgroup_max;
}

std::size_t device::storage_alignment() const noexcept {
    return static_cast<std::size_t>(std::max<VkDeviceSize>(4, impl->storage_offset_alignment));
}

void device::copy(buffer& source, buffer& destination) {
    copy(gpu::buffer_range(source), gpu::buffer_range(destination));
}

void device::copy(gpu::buffer_range<buffer> source, gpu::buffer_range<buffer> destination) {
    impl->require_recording();
    if (source.size() != destination.size()) throw std::invalid_argument("copy size mismatch");
    if (!source.size()) return;
    auto& s = *source.allocation().impl;
    auto& d = *destination.allocation().impl;
    impl->validate_copy_source(&source.allocation());
    if (d.storage.device != impl->device || &s == &d ||
        source.offset() % 4 || destination.offset() % 4 ||
        source.size() % 4 || d.kind == gpu::memory::upload || d.host_mapped)
        throw std::invalid_argument("invalid copy");
    // Readback allocations are only GPU copy destinations; publish each once after its final write.
    if (d.kind == gpu::memory::readback && d.last_use != impl->submitted + 1)
        impl->readbacks.push_back(&d);
    impl->use(s, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    impl->use(d, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    impl->flush_barriers();
    const VkBufferCopy region{source.offset(), destination.offset(), source.size()};
    vkCmdCopyBuffer(impl->active->commands, s.storage.handle, d.storage.handle, 1, &region);
}

void device::prepare_reads(std::span<buffer* const> reads) {
    impl->require_recording();
    if (reads.size() > UINT32_MAX) throw std::length_error("compute read frontier limit");
    for (auto* b : reads) {
        impl->validate_compute_buffer(b);
        impl->use(*b->impl, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
    }
    impl->flush_barriers();
}

void device::prepare_copy_sources(std::span<buffer* const> sources) {
    impl->require_recording();
    if (sources.size() > UINT32_MAX) throw std::length_error("copy source frontier limit");
    for (auto* b : sources) {
        impl->validate_copy_source(b);
        impl->use(*b->impl, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    }
    impl->flush_barriers();
}

template<class Binding>
void device::bind_dispatch(pipeline& kernel, std::span<const Binding> reads,
                           std::span<const Binding> writes, gpu::constants constants, buffer* arguments) {
    impl->require_recording();
    if (kernel.impl->owner != impl->device ||
        reads.size() != kernel.impl->layout.reads || writes.size() != kernel.impl->layout.writes ||
        constants.size() != kernel.impl->layout.parameter_words)
        throw std::invalid_argument("pipeline binding mismatch");
    const auto allocation = [](const Binding& b) -> buffer* {
        if constexpr (std::is_same_v<Binding, buffer*>) return b;
        else return b.allocation_ptr();
    };
    const auto range_offset = [](const Binding& b) -> std::size_t {
        if constexpr (std::is_same_v<Binding, buffer*>) return 0;
        else return b.offset();
    };
    const auto validate = [&](const Binding& binding) {
        const auto* b = allocation(binding);
        impl->validate_compute_buffer(b);
        if constexpr (!std::is_same_v<Binding, buffer*>) {
            if (!binding.size() || binding.size() % 4 || binding.offset() % storage_alignment())
                throw std::invalid_argument("invalid dispatch range");
            if (binding.size() > impl->storage_limit) throw std::length_error("storage buffer range exceeded");
        } else if (b->impl->bytes > impl->storage_limit) throw std::length_error("storage buffer range exceeded");
    };
    for (const auto& b : reads) validate(b);
    for (std::size_t i = 0; i < writes.size(); ++i) {
        validate(writes[i]);
        const auto* owner = allocation(writes[i]);
        const auto aliases = [&](const Binding& b) { return allocation(b) == owner; };
        if (std::any_of(reads.begin(), reads.end(), aliases) ||
            std::any_of(writes.begin(), writes.begin() + i, aliases))
            throw std::invalid_argument("aliased writable allocation");
    }
    auto& p = *kernel.impl;
    const bool new_layout = impl->bound_layout != p.pipeline_layout;
    impl->changed_bindings.clear();
    unsigned slot = 0;
    const auto bind = [&](const Binding& b, VkAccessFlags2 access) {
        auto& x = *allocation(b)->impl;
        const auto bytes = [&] {
            if constexpr (std::is_same_v<Binding, buffer*>) return x.bytes;
            else return b.size();
        }();
        impl->use(x, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, access);
        auto& previous = impl->bound_buffers[slot];
        const auto offset = range_offset(b);
        if (new_layout || previous.buffer != x.storage.handle ||
            previous.offset != offset || previous.range != bytes) {
            previous = {x.storage.handle, offset, bytes};
            VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            write.dstBinding = slot;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            write.pBufferInfo = &previous;
            impl->changed_bindings.push_back(write);
        }
        ++slot;
    };
    for (const auto& b : reads) bind(b, VK_ACCESS_2_SHADER_READ_BIT);
    for (const auto& b : writes) bind(b, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
    if (arguments) impl->use(*arguments->impl, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
    impl->flush_barriers();
    if (impl->bound_pipeline != p.state) {
        vkCmdBindPipeline(impl->active->commands, VK_PIPELINE_BIND_POINT_COMPUTE, p.state);
        impl->bound_pipeline = p.state;
    }
    if (!impl->changed_bindings.empty()) {
        impl->push_descriptors(impl->active->commands, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline_layout, 0,
                               static_cast<uint32_t>(impl->changed_bindings.size()), impl->changed_bindings.data());
        impl->bound_layout = p.pipeline_layout;
    }
    vkCmdPushConstants(impl->active->commands, p.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, static_cast<std::uint32_t>(constants.size() * sizeof(std::uint32_t)), constants.begin());
}

void device::dispatch(pipeline& kernel, gpu::groups groups, std::span<buffer* const> reads,
                      std::span<buffer* const> writes, gpu::constants constants) {
    if (!groups.x || !groups.y || !groups.z || groups.x > 65535 || groups.y > 65535 || groups.z > 65535)
        throw std::invalid_argument("invalid dispatch groups");
    bind_dispatch(kernel, reads, writes, constants);
    vkCmdDispatch(impl->active->commands, groups.x, groups.y, groups.z);
}

void device::dispatch(pipeline& kernel, gpu::groups groups,
                      std::span<const gpu::buffer_range<buffer>> reads,
                      std::span<const gpu::buffer_range<buffer>> writes, gpu::constants constants) {
    if (!groups.x || !groups.y || !groups.z || groups.x > 65535 || groups.y > 65535 || groups.z > 65535)
        throw std::invalid_argument("invalid dispatch groups");
    bind_dispatch(kernel, reads, writes, constants);
    vkCmdDispatch(impl->active->commands, groups.x, groups.y, groups.z);
}

template<class Binding>
void device::dispatch_indirect_impl(pipeline& kernel, buffer& arguments, std::span<const Binding> reads,
                                    std::span<const Binding> writes, gpu::constants constants) {
    const auto aliases = [&](const Binding& b) {
        if constexpr (std::is_same_v<Binding, buffer*>) return b == &arguments;
        else return b.allocation_ptr() == &arguments;
    };
    auto& packet = *arguments.impl;
    if (packet.storage.device != impl->device || packet.usage != gpu::buffer_usage::indirect ||
        std::any_of(reads.begin(), reads.end(), aliases) ||
        std::any_of(writes.begin(), writes.end(), aliases))
        throw std::invalid_argument("invalid indirect dispatch arguments");
    bind_dispatch(kernel, reads, writes, constants, &arguments);
    static_assert(sizeof(VkDispatchIndirectCommand) == sizeof(gpu::groups));
    vkCmdDispatchIndirect(impl->active->commands, packet.storage.handle, 0);
}

void device::dispatch_indirect(pipeline& kernel, buffer& arguments, std::span<buffer* const> reads,
                               std::span<buffer* const> writes, gpu::constants constants) {
    dispatch_indirect_impl(kernel, arguments, reads, writes, constants);
}

void device::dispatch_indirect(pipeline& kernel, buffer& arguments,
                               std::span<const gpu::buffer_range<buffer>> reads,
                               std::span<const gpu::buffer_range<buffer>> writes, gpu::constants constants) {
    dispatch_indirect_impl(kernel, arguments, reads, writes, constants);
}

void device::publish_host(buffer& storage) {
    impl->require_recording();
    auto& x = *storage.impl;
    if (x.storage.device != impl->device || x.kind != gpu::memory::host_visible || x.host_mapped)
        throw std::invalid_argument("invalid host publication");
    impl->use(x, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT);
    impl->flush_barriers();
}

std::uint64_t device::submit_async() {
    impl->require_recording();
    if (!impl->readbacks.empty()) {
        for (auto* readback : impl->readbacks)
            impl->use(*readback, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
        impl->flush_barriers();
        impl->readbacks.clear();
    }
    if (impl->active->timestamp_count) {
        auto& ctx = *impl->active;
        if (ctx.next_timestamp != ctx.timestamp_count) throw std::logic_error("missing timestamp marks");
        vkCmdWriteTimestamp2(ctx.commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, ctx.timestamps, 1);
    }
    check(vkEndCommandBuffer(impl->active->commands), "vkEndCommandBuffer");
    VkCommandBufferSubmitInfo commands{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    commands.commandBuffer = impl->active->commands;
    commands.deviceMask = 1;
    VkSemaphoreSubmitInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    signal.semaphore = impl->timeline;
    signal.value = impl->submitted + 1;
    signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &commands;
    submit.signalSemaphoreInfoCount = 1;
    submit.pSignalSemaphoreInfos = &signal;
    VkSemaphoreSubmitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    if (impl->recording_visibility > impl->visible) {
        wait.semaphore = impl->timeline;
        wait.value = impl->recording_visibility;
        wait.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        submit.waitSemaphoreInfoCount = 1;
        submit.pWaitSemaphoreInfos = &wait;
    }
    check(vkQueueSubmit2(impl->queue, 1, &submit, VK_NULL_HANDLE), "vkQueueSubmit2");
    impl->visible = impl->recording_visibility;
    impl->active->submission = ++impl->submitted;
    impl->recording = false;
    return impl->submitted;
}

bool device::ready(std::uint64_t submission) const {
    if (!submission || submission > impl->submitted)
        throw std::invalid_argument("invalid submission number");
    if (submission <= impl->completed) return true;
    check(vkGetSemaphoreCounterValue(impl->device, impl->timeline, &impl->completed),
          "vkGetSemaphoreCounterValue");
    return submission <= impl->completed;
}

void device::wait(std::uint64_t submission) {
    if (ready(submission)) return;
    VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wait.semaphoreCount = 1;
    wait.pSemaphores = &impl->timeline;
    wait.pValues = &submission;
    check(vkWaitSemaphores(impl->device, &wait, UINT64_MAX), "vkWaitSemaphores");
    impl->completed = submission;
}

void device::submit() { wait(submit_async()); }
}
