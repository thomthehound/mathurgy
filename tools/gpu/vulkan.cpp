#include <vulkan/vulkan.h>
#include <cstring>
#include "gemm_cases.hpp"

using namespace mathurgy::qualification;

namespace {
void check(VkResult status, const char* operation) {
    if (status != VK_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": VkResult " + std::to_string(status));
}

struct instance {
    VkInstance handle{};
    instance() {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "Mathurgy GPU qualification";
        app.apiVersion = VK_API_VERSION_1_4;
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

struct buffer {
    VkDevice device;
    VkBuffer handle{};
    VkDeviceMemory memory{};
    void* mapped{};
    explicit buffer(VkDevice dev) : device(dev) {}
    ~buffer() {
        if (mapped) vkUnmapMemory(device, memory);
        if (handle) vkDestroyBuffer(device, handle, nullptr);
        if (memory) vkFreeMemory(device, memory, nullptr);
    }
    buffer(const buffer&) = delete;

    void allocate(const VkPhysicalDeviceMemoryProperties& properties, VkDeviceSize size,
                  VkBufferUsageFlags usage) {
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = size;
        info.usage = usage;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(device, &info, nullptr, &handle), "vkCreateBuffer");
        VkMemoryRequirements requirements{};
        vkGetBufferMemoryRequirements(device, handle, &requirements);
        constexpr auto flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        uint32_t index = 0;
        while (index < properties.memoryTypeCount &&
               (!(requirements.memoryTypeBits & (1u << index)) ||
                (properties.memoryTypes[index].propertyFlags & flags) != flags)) ++index;
        if (index == properties.memoryTypeCount)
            throw std::runtime_error("host-coherent qualification buffer memory unavailable");
        VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocation.allocationSize = requirements.size;
        allocation.memoryTypeIndex = index;
        check(vkAllocateMemory(device, &allocation, nullptr, &memory), "vkAllocateMemory");
        check(vkBindBufferMemory(device, handle, memory, 0), "vkBindBufferMemory");
        check(vkMapMemory(device, memory, 0, size, 0, &mapped), "vkMapMemory");
    }
};

struct gpu {
    VkDevice device{};
    VkQueue queue{};
    VkPhysicalDeviceMemoryProperties memory_properties{};
    VkDescriptorSetLayout layout{};
    VkPipelineLayout pipeline_layout{};
    VkShaderModule module{};
    VkPipeline pipeline{};
    VkDescriptorPool descriptor_pool{};
    VkDescriptorSet descriptors{};
    VkCommandPool command_pool{};
    VkCommandBuffer commands{};

    gpu() = default;
    gpu(const gpu&) = delete;
    ~gpu() {
        if (!device) return;
        if (command_pool) vkDestroyCommandPool(device, command_pool, nullptr);
        if (descriptor_pool) vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
        if (pipeline) vkDestroyPipeline(device, pipeline, nullptr);
        if (module) vkDestroyShaderModule(device, module, nullptr);
        if (pipeline_layout) vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
        if (layout) vkDestroyDescriptorSetLayout(device, layout, nullptr);
        vkDestroyDevice(device, nullptr);
    }

    void initialize(VkPhysicalDevice adapter, std::span<const char> shader) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(adapter, &props);
        if (props.apiVersion < VK_API_VERSION_1_4) throw std::runtime_error("Vulkan 1.4 required");
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) throw std::runtime_error("physical adapter required");
        std::cout << "Vulkan adapter: " << props.deviceName << ", vendor " << props.vendorID
                  << ", device " << props.deviceID << ", driver " << props.driverVersion << '\n';
        vkGetPhysicalDeviceMemoryProperties(adapter, &memory_properties);
        uint32_t count{};
        vkGetPhysicalDeviceQueueFamilyProperties(adapter, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(adapter, &count, families.data());
        uint32_t family = 0;
        while (family < count && (!(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT) ||
                                  families[family].queueCount == 0)) ++family;
        if (family == count) throw std::runtime_error("compute queue unavailable");
        const float priority = 1.f;
        VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queue_info.queueFamilyIndex = family;
        queue_info.queueCount = 1;
        queue_info.pQueuePriorities = &priority;
        VkDeviceCreateInfo info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        info.queueCreateInfoCount = 1;
        info.pQueueCreateInfos = &queue_info;
        check(vkCreateDevice(adapter, &info, nullptr, &device), "vkCreateDevice");
        vkGetDeviceQueue(device, family, 0, &queue);

        VkDescriptorSetLayoutBinding bindings[4]{};
        for (uint32_t i = 0; i < 4; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = i == 3 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        layout_info.bindingCount = 4;
        layout_info.pBindings = bindings;
        check(vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &layout), "vkCreateDescriptorSetLayout");
        VkPipelineLayoutCreateInfo pipeline_layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pipeline_layout_info.setLayoutCount = 1;
        pipeline_layout_info.pSetLayouts = &layout;
        check(vkCreatePipelineLayout(device, &pipeline_layout_info, nullptr, &pipeline_layout), "vkCreatePipelineLayout");
        if (shader.size() % sizeof(uint32_t) != 0) throw std::runtime_error("invalid SPIR-V size");
        std::vector<uint32_t> words(shader.size() / sizeof(uint32_t));
        std::memcpy(words.data(), shader.data(), shader.size());
        VkShaderModuleCreateInfo shader_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        shader_info.codeSize = shader.size();
        shader_info.pCode = words.data();
        check(vkCreateShaderModule(device, &shader_info, nullptr, &module), "vkCreateShaderModule");
        VkComputePipelineCreateInfo pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pipeline_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipeline_info.stage.module = module;
        pipeline_info.stage.pName = "main";
        pipeline_info.layout = pipeline_layout;
        check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline), "vkCreateComputePipelines");

        const VkDescriptorPoolSize sizes[]{{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3},
                                           {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}};
        VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool_info.maxSets = 1;
        pool_info.poolSizeCount = 2;
        pool_info.pPoolSizes = sizes;
        check(vkCreateDescriptorPool(device, &pool_info, nullptr, &descriptor_pool), "vkCreateDescriptorPool");
        VkDescriptorSetAllocateInfo set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        set_info.descriptorPool = descriptor_pool;
        set_info.descriptorSetCount = 1;
        set_info.pSetLayouts = &layout;
        check(vkAllocateDescriptorSets(device, &set_info, &descriptors), "vkAllocateDescriptorSets");
        VkCommandPoolCreateInfo commands_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        commands_info.queueFamilyIndex = family;
        check(vkCreateCommandPool(device, &commands_info, nullptr, &command_pool), "vkCreateCommandPool");
        VkCommandBufferAllocateInfo alloc_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        alloc_info.commandPool = command_pool;
        alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        alloc_info.commandBufferCount = 1;
        check(vkAllocateCommandBuffers(device, &alloc_info, &commands), "vkAllocateCommandBuffers");
    }

    void execute(dimensions d, std::span<const float> a, std::span<const float> b, std::span<float> c) {
        buffer input_a(device), input_b(device), output(device), params(device);
        input_a.allocate(memory_properties, a.size_bytes(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        input_b.allocate(memory_properties, b.size_bytes(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        output.allocate(memory_properties, c.size_bytes(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        params.allocate(memory_properties, sizeof(d), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        std::memcpy(input_a.mapped, a.data(), a.size_bytes());
        std::memcpy(input_b.mapped, b.data(), b.size_bytes());
        std::memcpy(output.mapped, c.data(), c.size_bytes());
        std::memcpy(params.mapped, &d, sizeof(d));
        VkDescriptorBufferInfo buffers[]{{input_a.handle, 0, a.size_bytes()},
                                         {input_b.handle, 0, b.size_bytes()},
                                         {output.handle, 0, c.size_bytes()},
                                         {params.handle, 0, sizeof(d)}};
        VkWriteDescriptorSet writes[4]{};
        for (uint32_t i = 0; i < 4; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = descriptors;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = i == 3 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &buffers[i];
        }
        vkUpdateDescriptorSets(device, 4, writes, 0, nullptr);
        check(vkResetCommandPool(device, command_pool, 0), "vkResetCommandPool");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(commands, &begin), "vkBeginCommandBuffer");
        vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1,
                                &descriptors, 0, nullptr);
        vkCmdDispatch(commands, (d.cols + 15) / 16, (d.rows + 15) / 16, 1);
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &barrier, 0, nullptr, 0, nullptr);
        check(vkEndCommandBuffer(commands), "vkEndCommandBuffer");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &commands;
        check(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE), "vkQueueSubmit");
        check(vkQueueWaitIdle(queue), "vkQueueWaitIdle");
        std::memcpy(c.data(), output.mapped, c.size_bytes());
    }
};
}

int main(int argc, char** argv) {
    try {
        const instance api;
        const auto adapters = api.adapters();
        if (argc == 2 && std::string_view(argv[1]) == "--list") {
            for (std::size_t i = 0; i < adapters.size(); ++i) {
                VkPhysicalDeviceProperties properties{};
                vkGetPhysicalDeviceProperties(adapters[i], &properties);
                std::cout << i << ": " << properties.deviceName
                          << (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU ? " (software)" : "") << '\n';
            }
            return 0;
        }
        if (argc != 3) throw std::invalid_argument("usage: mathurgy-qualify-vulkan <gemm.spv> <adapter-index> | --list");
        const auto shader = read_shader(argv[1]);
        gpu device;
        device.initialize(adapters.at(adapter_index(argv[2])), shader);
        qualify_gemm([&](auto d, auto a, auto b, auto c) { device.execute(d, a, b, c); });
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
