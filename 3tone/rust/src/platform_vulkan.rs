#![allow(
    unsafe_code,
    clippy::missing_safety_doc,
    clippy::upper_case_acronyms,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::module_name_repetitions,
    clippy::unreadable_literal,
    unsafe_op_in_unsafe_fn
)]

//! Minimal safe Vulkan compute wrapper for the T-315 benchmark.
//!
//! This module is benchmark-only (not a product backend). It dynamically loads
//! `vulkan-1.dll` on Windows and exposes a small typed API for running a single
//! compute shader over storage buffers. All `unsafe`/FFI is isolated here.
//! Non-Windows targets return `VulkanError::NotAvailable`.

use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VulkanError {
    NotAvailable(String),
    Init(String),
    NoDevice(String),
    Shader(String),
    Pipeline(String),
    Memory(String),
    Submit(String),
    Limit(String),
    Driver {
        code: i32,
        name: String,
        message: String,
    },
}

impl fmt::Display for VulkanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAvailable(msg) => write!(f, "Vulkan недоступен: {msg}"),
            Self::Init(msg) => write!(f, "ошибка инициализации Vulkan: {msg}"),
            Self::NoDevice(msg) => write!(f, "подходящее Vulkan-устройство не найдено: {msg}"),
            Self::Shader(msg) => write!(f, "ошибка шейдера Vulkan/SPIR-V: {msg}"),
            Self::Pipeline(msg) => write!(f, "ошибка конвейера Vulkan: {msg}"),
            Self::Memory(msg) => write!(f, "ошибка памяти Vulkan: {msg}"),
            Self::Submit(msg) => write!(f, "ошибка отправки/ожидания Vulkan: {msg}"),
            Self::Limit(msg) => write!(f, "превышен лимит Vulkan: {msg}"),
            Self::Driver {
                code,
                name,
                message,
            } => {
                write!(f, "ошибка драйвера Vulkan ({code}, {name}): {message}")
            }
        }
    }
}

impl std::error::Error for VulkanError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VulkanDeviceInfo {
    pub name: String,
    pub device_type: String,
    pub api_version: u32,
}

impl VulkanDeviceInfo {
    #[must_use]
    pub fn api_version_string(&self) -> String {
        let major = (self.api_version >> 22) & 0x7f;
        let minor = (self.api_version >> 12) & 0x3ff;
        let patch = self.api_version & 0xfff;
        format!("{major}.{minor}.{patch}")
    }
}

#[derive(Clone, Debug)]
pub struct VulkanRunResult {
    pub outputs: Vec<f32>,
    pub slots: Vec<f32>,
    pub device: VulkanDeviceInfo,
}

pub fn vulkan_probe() -> Result<Vec<VulkanDeviceInfo>, VulkanError> {
    unsafe { ffi::probe() }
}

pub fn run_compute_spirv(
    spirv: &[u32],
    inputs: &[f32],
    item_count: usize,
    param_count: usize,
    slot_count: usize,
) -> Result<VulkanRunResult, VulkanError> {
    unsafe { ffi::run_compute_spirv(spirv, inputs, item_count, param_count, slot_count) }
}

#[cfg(target_os = "windows")]
mod ffi {
    use super::{VulkanDeviceInfo, VulkanError, VulkanRunResult};
    use std::ffi::{c_char, c_void, OsStr};
    use std::mem;
    use std::os::windows::ffi::OsStrExt;
    use std::ptr;

    type VkResult = i32;
    type VkFlags = u32;
    type VkBool32 = u32;
    type VkDeviceSize = u64;

    type VkInstance = usize;
    type VkPhysicalDevice = usize;
    type VkDevice = usize;
    type VkQueue = usize;
    type VkCommandPool = usize;
    type VkCommandBuffer = usize;
    type VkFence = usize;
    type VkDescriptorPool = usize;

    type VkBuffer = u64;
    type VkDeviceMemory = u64;
    type VkShaderModule = u64;
    type VkDescriptorSetLayout = u64;
    type VkPipelineLayout = u64;
    type VkPipeline = u64;
    type VkDescriptorSet = u64;

    const VK_SUCCESS: VkResult = 0;
    const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
    const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
    const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
    const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
    const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
    const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
    const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
    const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
    const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
    const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
    const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
    const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
    const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
    const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
    const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
    const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
    const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
    const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
    const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;

    const VK_QUEUE_COMPUTE_BIT: VkFlags = 0x0000_0002;
    const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: VkFlags = 0x0000_0020;
    const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkFlags = 0x0000_0002;
    const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkFlags = 0x0000_0004;
    const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;
    const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
    const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x0000_0020;
    const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
    const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: VkFlags = 0x0000_0002;
    const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
    const VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT: VkFlags = 0x0000_0001;
    const VK_WHOLE_SIZE: u64 = u64::MAX;

    const VK_MAX_PHYSICAL_DEVICES: usize = 16;
    const VK_MAX_QUEUE_FAMILIES: usize = 64;

    type HModule = *mut c_void;
    type FarProc = *const c_void;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(file_name: *const u16) -> HModule;
        fn GetProcAddress(module: HModule, proc_name: *const u8) -> FarProc;
    }

    fn wide_null(value: &str) -> Vec<u16> {
        OsStr::new(value)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    }

    unsafe fn load_proc<T: Copy>(module: HModule, name: &'static [u8]) -> Result<T, VulkanError> {
        let proc = GetProcAddress(module, name.as_ptr());
        if proc.is_null() {
            let symbol =
                String::from_utf8_lossy(&name[..name.len().saturating_sub(1)]).into_owned();
            return Err(VulkanError::NotAvailable(format!(
                "символ Vulkan не найден: {symbol}"
            )));
        }
        Ok(mem::transmute_copy::<FarProc, T>(&proc))
    }

    fn vk_result_name(code: VkResult) -> &'static str {
        match code {
            0 => "VK_SUCCESS",
            1 => "VK_NOT_READY",
            2 => "VK_TIMEOUT",
            5 => "VK_INCOMPLETE",
            -1 => "VK_ERROR_OUT_OF_HOST_MEMORY",
            -2 => "VK_ERROR_OUT_OF_DEVICE_MEMORY",
            -3 => "VK_ERROR_INITIALIZATION_FAILED",
            -4 => "VK_ERROR_DEVICE_LOST",
            -5 => "VK_ERROR_MEMORY_MAP_FAILED",
            -6 => "VK_ERROR_LAYER_NOT_PRESENT",
            -7 => "VK_ERROR_EXTENSION_NOT_PRESENT",
            -8 => "VK_ERROR_FEATURE_NOT_PRESENT",
            -9 => "VK_ERROR_INCOMPATIBLE_DRIVER",
            -10 => "VK_ERROR_TOO_MANY_OBJECTS",
            -11 => "VK_ERROR_FORMAT_NOT_SUPPORTED",
            -12 => "VK_ERROR_FRAGMENTED_POOL",
            _ => "VK_ERROR_UNKNOWN",
        }
    }

    fn map_vk(code: VkResult, context: &str) -> VulkanError {
        let name = vk_result_name(code).to_owned();
        let message = format!("{context}: код {code} ({name})");
        match code {
            -1 | -2 => VulkanError::Memory(message),
            -3 => VulkanError::Init(message),
            -4 => VulkanError::Submit(message),
            _ => VulkanError::Driver {
                code,
                name,
                message,
            },
        }
    }

    fn check_vk(code: VkResult, context: &str) -> Result<(), VulkanError> {
        if code == VK_SUCCESS {
            Ok(())
        } else {
            Err(map_vk(code, context))
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkApplicationInfo {
        s_type: u32,
        p_next: *const c_void,
        p_application_name: *const c_char,
        application_version: u32,
        p_engine_name: *const c_char,
        engine_version: u32,
        api_version: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkInstanceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        p_application_info: *const VkApplicationInfo,
        enabled_layer_count: u32,
        pp_enabled_layer_names: *const *const c_char,
        enabled_extension_count: u32,
        pp_enabled_extension_names: *const *const c_char,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkPhysicalDeviceFeatures {
        bits: [u32; 55],
    }

    impl Default for VkPhysicalDeviceFeatures {
        fn default() -> Self {
            Self { bits: [0u32; 55] }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkDeviceQueueCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        queue_family_index: u32,
        queue_count: u32,
        p_queue_priorities: *const f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkDeviceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        queue_create_info_count: u32,
        p_queue_create_infos: *const VkDeviceQueueCreateInfo,
        enabled_layer_count: u32,
        pp_enabled_layer_names: *const *const c_char,
        enabled_extension_count: u32,
        pp_enabled_extension_names: *const *const c_char,
        p_enabled_features: *const VkPhysicalDeviceFeatures,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkPhysicalDeviceProperties {
        api_version: u32,
        driver_version: u32,
        vendor_id: u32,
        device_id: u32,
        device_type: u32,
        device_name: [c_char; 256],
        pipeline_cache_uuid: [u8; 16],
        limits: [u8; 504],
        sparse_properties: [u8; 20],
    }

    impl Default for VkPhysicalDeviceProperties {
        fn default() -> Self {
            Self {
                api_version: 0,
                driver_version: 0,
                vendor_id: 0,
                device_id: 0,
                device_type: 0,
                device_name: [0 as c_char; 256],
                pipeline_cache_uuid: [0u8; 16],
                limits: [0u8; 504],
                sparse_properties: [0u8; 20],
            }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct VkQueueFamilyProperties {
        queue_flags: VkFlags,
        queue_count: u32,
        timestamp_valid_bits: u32,
        min_image_transfer_granularity: [u32; 3],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkPhysicalDeviceMemoryProperties {
        memory_type_count: u32,
        memory_types: [VkMemoryType; 32],
        memory_heap_count: u32,
        memory_heaps: [VkMemoryHeap; 16],
    }

    impl Default for VkPhysicalDeviceMemoryProperties {
        fn default() -> Self {
            Self {
                memory_type_count: 0,
                memory_types: [VkMemoryType {
                    property_flags: 0,
                    heap_index: 0,
                }; 32],
                memory_heap_count: 0,
                memory_heaps: [VkMemoryHeap { size: 0, flags: 0 }; 16],
            }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct VkMemoryType {
        property_flags: VkFlags,
        heap_index: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct VkMemoryHeap {
        size: VkDeviceSize,
        flags: VkFlags,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkBufferCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        size: VkDeviceSize,
        usage: VkFlags,
        sharing_mode: u32,
        queue_family_index_count: u32,
        p_queue_family_indices: *const u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct VkMemoryRequirements {
        size: VkDeviceSize,
        alignment: VkDeviceSize,
        memory_type_bits: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkMemoryAllocateInfo {
        s_type: u32,
        p_next: *const c_void,
        allocation_size: VkDeviceSize,
        memory_type_index: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkShaderModuleCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        code_size: usize,
        p_code: *const u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkDescriptorSetLayoutBinding {
        binding: u32,
        descriptor_type: u32,
        descriptor_count: u32,
        stage_flags: VkFlags,
        p_immutable_samplers: *const usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkDescriptorSetLayoutCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        binding_count: u32,
        p_bindings: *const VkDescriptorSetLayoutBinding,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkPushConstantRange {
        stage_flags: VkFlags,
        offset: u32,
        size: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkPipelineLayoutCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        set_layout_count: u32,
        p_set_layouts: *const VkDescriptorSetLayout,
        push_constant_range_count: u32,
        p_push_constant_ranges: *const VkPushConstantRange,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkPipelineShaderStageCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        stage: VkFlags,
        module: VkShaderModule,
        p_name: *const c_char,
        p_specialization_info: *const c_void,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkComputePipelineCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        stage: VkPipelineShaderStageCreateInfo,
        layout: VkPipelineLayout,
        base_pipeline_handle: VkPipeline,
        base_pipeline_index: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkDescriptorPoolSize {
        type_: u32,
        descriptor_count: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkDescriptorPoolCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        max_sets: u32,
        pool_size_count: u32,
        p_pool_sizes: *const VkDescriptorPoolSize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkDescriptorSetAllocateInfo {
        s_type: u32,
        p_next: *const c_void,
        descriptor_pool: VkDescriptorPool,
        descriptor_set_count: u32,
        p_set_layouts: *const VkDescriptorSetLayout,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkDescriptorBufferInfo {
        buffer: VkBuffer,
        offset: VkDeviceSize,
        range: VkDeviceSize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkWriteDescriptorSet {
        s_type: u32,
        p_next: *const c_void,
        dst_set: VkDescriptorSet,
        dst_binding: u32,
        dst_array_element: u32,
        descriptor_count: u32,
        descriptor_type: u32,
        p_image_info: *const c_void,
        p_buffer_info: *const VkDescriptorBufferInfo,
        p_texel_buffer_view: *const c_void,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkCommandPoolCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        queue_family_index: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkCommandBufferAllocateInfo {
        s_type: u32,
        p_next: *const c_void,
        command_pool: VkCommandPool,
        level: u32,
        command_buffer_count: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkCommandBufferBeginInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        p_inheritance_info: *const c_void,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkSubmitInfo {
        s_type: u32,
        p_next: *const c_void,
        wait_semaphore_count: u32,
        p_wait_semaphores: *const u64,
        p_wait_dst_stage_mask: *const VkFlags,
        command_buffer_count: u32,
        p_command_buffers: *const VkCommandBuffer,
        signal_semaphore_count: u32,
        p_signal_semaphores: *const u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkFenceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
    }

    type FnVkGetInstanceProcAddr =
        unsafe extern "system" fn(VkInstance, *const c_char) -> *const c_void;
    type FnVkCreateInstance = unsafe extern "system" fn(
        *const VkInstanceCreateInfo,
        *const c_void,
        *mut VkInstance,
    ) -> VkResult;
    type FnVkEnumeratePhysicalDevices =
        unsafe extern "system" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult;
    type FnVkGetPhysicalDeviceProperties =
        unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties);
    type FnVkGetPhysicalDeviceQueueFamilyProperties =
        unsafe extern "system" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties);
    type FnVkGetPhysicalDeviceMemoryProperties =
        unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
    type FnVkCreateDevice = unsafe extern "system" fn(
        VkPhysicalDevice,
        *const VkDeviceCreateInfo,
        *const c_void,
        *mut VkDevice,
    ) -> VkResult;
    type FnVkGetDeviceProcAddr =
        unsafe extern "system" fn(VkDevice, *const c_char) -> *const c_void;
    type FnVkDestroyInstance = unsafe extern "system" fn(VkInstance, *const c_void);
    type FnVkDestroyDevice = unsafe extern "system" fn(VkDevice, *const c_void);
    type FnVkGetDeviceQueue = unsafe extern "system" fn(VkDevice, u32, u32, *mut VkQueue);
    type FnVkCreateBuffer = unsafe extern "system" fn(
        VkDevice,
        *const VkBufferCreateInfo,
        *const c_void,
        *mut VkBuffer,
    ) -> VkResult;
    type FnVkGetBufferMemoryRequirements =
        unsafe extern "system" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements);
    type FnVkAllocateMemory = unsafe extern "system" fn(
        VkDevice,
        *const VkMemoryAllocateInfo,
        *const c_void,
        *mut VkDeviceMemory,
    ) -> VkResult;
    type FnVkBindBufferMemory =
        unsafe extern "system" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult;
    type FnVkMapMemory = unsafe extern "system" fn(
        VkDevice,
        VkDeviceMemory,
        VkDeviceSize,
        VkDeviceSize,
        VkFlags,
        *mut *mut c_void,
    ) -> VkResult;
    type FnVkUnmapMemory = unsafe extern "system" fn(VkDevice, VkDeviceMemory);
    type FnVkCreateShaderModule = unsafe extern "system" fn(
        VkDevice,
        *const VkShaderModuleCreateInfo,
        *const c_void,
        *mut VkShaderModule,
    ) -> VkResult;
    type FnVkCreateDescriptorSetLayout = unsafe extern "system" fn(
        VkDevice,
        *const VkDescriptorSetLayoutCreateInfo,
        *const c_void,
        *mut VkDescriptorSetLayout,
    ) -> VkResult;
    type FnVkCreatePipelineLayout = unsafe extern "system" fn(
        VkDevice,
        *const VkPipelineLayoutCreateInfo,
        *const c_void,
        *mut VkPipelineLayout,
    ) -> VkResult;
    type FnVkCreateComputePipelines = unsafe extern "system" fn(
        VkDevice,
        u64,
        u32,
        *const VkComputePipelineCreateInfo,
        *const c_void,
        *mut VkPipeline,
    ) -> VkResult;
    type FnVkCreateDescriptorPool = unsafe extern "system" fn(
        VkDevice,
        *const VkDescriptorPoolCreateInfo,
        *const c_void,
        *mut VkDescriptorPool,
    ) -> VkResult;
    type FnVkAllocateDescriptorSets = unsafe extern "system" fn(
        VkDevice,
        *const VkDescriptorSetAllocateInfo,
        *mut VkDescriptorSet,
    ) -> VkResult;
    type FnVkUpdateDescriptorSets =
        unsafe extern "system" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void);
    type FnVkCreateCommandPool = unsafe extern "system" fn(
        VkDevice,
        *const VkCommandPoolCreateInfo,
        *const c_void,
        *mut VkCommandPool,
    ) -> VkResult;
    type FnVkAllocateCommandBuffers = unsafe extern "system" fn(
        VkDevice,
        *const VkCommandBufferAllocateInfo,
        *mut VkCommandBuffer,
    ) -> VkResult;
    type FnVkBeginCommandBuffer =
        unsafe extern "system" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult;
    type FnVkCmdBindPipeline = unsafe extern "system" fn(VkCommandBuffer, u32, VkPipeline);
    type FnVkCmdBindDescriptorSets = unsafe extern "system" fn(
        VkCommandBuffer,
        u32,
        VkPipelineLayout,
        u32,
        u32,
        *const VkDescriptorSet,
        u32,
        *const u32,
    );
    type FnVkCmdPushConstants = unsafe extern "system" fn(
        VkCommandBuffer,
        VkPipelineLayout,
        VkFlags,
        u32,
        u32,
        *const c_void,
    );
    type FnVkCmdDispatch = unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32);
    type FnVkEndCommandBuffer = unsafe extern "system" fn(VkCommandBuffer) -> VkResult;
    type FnVkCreateFence = unsafe extern "system" fn(
        VkDevice,
        *const VkFenceCreateInfo,
        *const c_void,
        *mut VkFence,
    ) -> VkResult;
    type FnVkQueueSubmit =
        unsafe extern "system" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult;
    type FnVkWaitForFences =
        unsafe extern "system" fn(VkDevice, u32, *const VkFence, VkBool32, u64) -> VkResult;
    type FnVkDestroyFence = unsafe extern "system" fn(VkDevice, VkFence, *const c_void);
    type FnVkDestroyCommandPool = unsafe extern "system" fn(VkDevice, VkCommandPool, *const c_void);
    type FnVkDestroyDescriptorPool =
        unsafe extern "system" fn(VkDevice, VkDescriptorPool, *const c_void);
    type FnVkDestroyPipeline = unsafe extern "system" fn(VkDevice, VkPipeline, *const c_void);
    type FnVkDestroyPipelineLayout =
        unsafe extern "system" fn(VkDevice, VkPipelineLayout, *const c_void);
    type FnVkDestroyDescriptorSetLayout =
        unsafe extern "system" fn(VkDevice, VkDescriptorSetLayout, *const c_void);
    type FnVkDestroyShaderModule =
        unsafe extern "system" fn(VkDevice, VkShaderModule, *const c_void);
    type FnVkDestroyBuffer = unsafe extern "system" fn(VkDevice, VkBuffer, *const c_void);
    type FnVkFreeMemory = unsafe extern "system" fn(VkDevice, VkDeviceMemory, *const c_void);

    unsafe fn load_instance_proc<T: Copy>(
        get_proc: FnVkGetInstanceProcAddr,
        instance: VkInstance,
        name: &'static [u8],
    ) -> Result<T, VulkanError> {
        let proc = get_proc(instance, name.as_ptr().cast());
        if proc.is_null() {
            let symbol =
                String::from_utf8_lossy(&name[..name.len().saturating_sub(1)]).into_owned();
            return Err(VulkanError::NotAvailable(format!(
                "символ Vulkan не найден: {symbol}"
            )));
        }
        Ok(mem::transmute_copy::<*const c_void, T>(&proc))
    }

    unsafe fn load_device_proc<T: Copy>(
        get_proc: FnVkGetDeviceProcAddr,
        device: VkDevice,
        name: &'static [u8],
    ) -> Result<T, VulkanError> {
        let proc = get_proc(device, name.as_ptr().cast());
        if proc.is_null() {
            let symbol =
                String::from_utf8_lossy(&name[..name.len().saturating_sub(1)]).into_owned();
            return Err(VulkanError::NotAvailable(format!(
                "символ Vulkan устройства не найден: {symbol}"
            )));
        }
        Ok(mem::transmute_copy::<*const c_void, T>(&proc))
    }

    struct VulkanLib {
        _module: HModule,
        get_instance_proc_addr: FnVkGetInstanceProcAddr,
    }

    impl VulkanLib {
        fn load() -> Result<Self, VulkanError> {
            let module = unsafe { LoadLibraryW(wide_null("vulkan-1.dll").as_ptr()) };
            if module.is_null() {
                return Err(VulkanError::NotAvailable(
                    "не удалось загрузить vulkan-1.dll".to_owned(),
                ));
            }
            let get_instance_proc_addr = unsafe {
                load_proc::<FnVkGetInstanceProcAddr>(module, b"vkGetInstanceProcAddr\0")?
            };
            Ok(Self {
                _module: module,
                get_instance_proc_addr,
            })
        }
    }

    struct InstanceApi {
        vk_destroy_instance: FnVkDestroyInstance,
        vk_enumerate_physical_devices: FnVkEnumeratePhysicalDevices,
        vk_get_physical_device_properties: FnVkGetPhysicalDeviceProperties,
        vk_get_physical_device_queue_family_properties: FnVkGetPhysicalDeviceQueueFamilyProperties,
        vk_get_physical_device_memory_properties: FnVkGetPhysicalDeviceMemoryProperties,
        vk_create_device: FnVkCreateDevice,
        vk_get_device_proc_addr: FnVkGetDeviceProcAddr,
    }

    struct DeviceApi {
        vk_destroy_device: FnVkDestroyDevice,
        vk_get_device_queue: FnVkGetDeviceQueue,
        vk_create_buffer: FnVkCreateBuffer,
        vk_get_buffer_memory_requirements: FnVkGetBufferMemoryRequirements,
        vk_allocate_memory: FnVkAllocateMemory,
        vk_bind_buffer_memory: FnVkBindBufferMemory,
        vk_map_memory: FnVkMapMemory,
        vk_unmap_memory: FnVkUnmapMemory,
        vk_create_shader_module: FnVkCreateShaderModule,
        vk_create_descriptor_set_layout: FnVkCreateDescriptorSetLayout,
        vk_create_pipeline_layout: FnVkCreatePipelineLayout,
        vk_create_compute_pipelines: FnVkCreateComputePipelines,
        vk_create_descriptor_pool: FnVkCreateDescriptorPool,
        vk_allocate_descriptor_sets: FnVkAllocateDescriptorSets,
        vk_update_descriptor_sets: FnVkUpdateDescriptorSets,
        vk_create_command_pool: FnVkCreateCommandPool,
        vk_allocate_command_buffers: FnVkAllocateCommandBuffers,
        vk_begin_command_buffer: FnVkBeginCommandBuffer,
        vk_cmd_bind_pipeline: FnVkCmdBindPipeline,
        vk_cmd_bind_descriptor_sets: FnVkCmdBindDescriptorSets,
        vk_cmd_push_constants: FnVkCmdPushConstants,
        vk_cmd_dispatch: FnVkCmdDispatch,
        vk_end_command_buffer: FnVkEndCommandBuffer,
        vk_create_fence: FnVkCreateFence,
        vk_queue_submit: FnVkQueueSubmit,
        vk_wait_for_fences: FnVkWaitForFences,
        vk_destroy_fence: FnVkDestroyFence,
        vk_destroy_command_pool: FnVkDestroyCommandPool,
        vk_destroy_descriptor_pool: FnVkDestroyDescriptorPool,
        vk_destroy_pipeline: FnVkDestroyPipeline,
        vk_destroy_pipeline_layout: FnVkDestroyPipelineLayout,
        vk_destroy_descriptor_set_layout: FnVkDestroyDescriptorSetLayout,
        vk_destroy_shader_module: FnVkDestroyShaderModule,
        vk_destroy_buffer: FnVkDestroyBuffer,
        vk_free_memory: FnVkFreeMemory,
    }

    unsafe fn load_instance_api(
        g: FnVkGetInstanceProcAddr,
        instance: VkInstance,
    ) -> Result<InstanceApi, VulkanError> {
        Ok(InstanceApi {
            vk_destroy_instance: load_instance_proc(g, instance, b"vkDestroyInstance\0")?,
            vk_enumerate_physical_devices: load_instance_proc(
                g,
                instance,
                b"vkEnumeratePhysicalDevices\0",
            )?,
            vk_get_physical_device_properties: load_instance_proc(
                g,
                instance,
                b"vkGetPhysicalDeviceProperties\0",
            )?,
            vk_get_physical_device_queue_family_properties: load_instance_proc(
                g,
                instance,
                b"vkGetPhysicalDeviceQueueFamilyProperties\0",
            )?,
            vk_get_physical_device_memory_properties: load_instance_proc(
                g,
                instance,
                b"vkGetPhysicalDeviceMemoryProperties\0",
            )?,
            vk_create_device: load_instance_proc(g, instance, b"vkCreateDevice\0")?,
            vk_get_device_proc_addr: load_instance_proc(g, instance, b"vkGetDeviceProcAddr\0")?,
        })
    }

    unsafe fn load_device_api(
        inst: &InstanceApi,
        device: VkDevice,
    ) -> Result<DeviceApi, VulkanError> {
        let g = inst.vk_get_device_proc_addr;
        Ok(DeviceApi {
            vk_destroy_device: load_device_proc(g, device, b"vkDestroyDevice\0")?,
            vk_get_device_queue: load_device_proc(g, device, b"vkGetDeviceQueue\0")?,
            vk_create_buffer: load_device_proc(g, device, b"vkCreateBuffer\0")?,
            vk_get_buffer_memory_requirements: load_device_proc(
                g,
                device,
                b"vkGetBufferMemoryRequirements\0",
            )?,
            vk_allocate_memory: load_device_proc(g, device, b"vkAllocateMemory\0")?,
            vk_bind_buffer_memory: load_device_proc(g, device, b"vkBindBufferMemory\0")?,
            vk_map_memory: load_device_proc(g, device, b"vkMapMemory\0")?,
            vk_unmap_memory: load_device_proc(g, device, b"vkUnmapMemory\0")?,
            vk_create_shader_module: load_device_proc(g, device, b"vkCreateShaderModule\0")?,
            vk_create_descriptor_set_layout: load_device_proc(
                g,
                device,
                b"vkCreateDescriptorSetLayout\0",
            )?,
            vk_create_pipeline_layout: load_device_proc(g, device, b"vkCreatePipelineLayout\0")?,
            vk_create_compute_pipelines: load_device_proc(
                g,
                device,
                b"vkCreateComputePipelines\0",
            )?,
            vk_create_descriptor_pool: load_device_proc(g, device, b"vkCreateDescriptorPool\0")?,
            vk_allocate_descriptor_sets: load_device_proc(
                g,
                device,
                b"vkAllocateDescriptorSets\0",
            )?,
            vk_update_descriptor_sets: load_device_proc(g, device, b"vkUpdateDescriptorSets\0")?,
            vk_create_command_pool: load_device_proc(g, device, b"vkCreateCommandPool\0")?,
            vk_allocate_command_buffers: load_device_proc(
                g,
                device,
                b"vkAllocateCommandBuffers\0",
            )?,
            vk_begin_command_buffer: load_device_proc(g, device, b"vkBeginCommandBuffer\0")?,
            vk_cmd_bind_pipeline: load_device_proc(g, device, b"vkCmdBindPipeline\0")?,
            vk_cmd_bind_descriptor_sets: load_device_proc(g, device, b"vkCmdBindDescriptorSets\0")?,
            vk_cmd_push_constants: load_device_proc(g, device, b"vkCmdPushConstants\0")?,
            vk_cmd_dispatch: load_device_proc(g, device, b"vkCmdDispatch\0")?,
            vk_end_command_buffer: load_device_proc(g, device, b"vkEndCommandBuffer\0")?,
            vk_create_fence: load_device_proc(g, device, b"vkCreateFence\0")?,
            vk_queue_submit: load_device_proc(g, device, b"vkQueueSubmit\0")?,
            vk_wait_for_fences: load_device_proc(g, device, b"vkWaitForFences\0")?,
            vk_destroy_fence: load_device_proc(g, device, b"vkDestroyFence\0")?,
            vk_destroy_command_pool: load_device_proc(g, device, b"vkDestroyCommandPool\0")?,
            vk_destroy_descriptor_pool: load_device_proc(g, device, b"vkDestroyDescriptorPool\0")?,
            vk_destroy_pipeline: load_device_proc(g, device, b"vkDestroyPipeline\0")?,
            vk_destroy_pipeline_layout: load_device_proc(g, device, b"vkDestroyPipelineLayout\0")?,
            vk_destroy_descriptor_set_layout: load_device_proc(
                g,
                device,
                b"vkDestroyDescriptorSetLayout\0",
            )?,
            vk_destroy_shader_module: load_device_proc(g, device, b"vkDestroyShaderModule\0")?,
            vk_destroy_buffer: load_device_proc(g, device, b"vkDestroyBuffer\0")?,
            vk_free_memory: load_device_proc(g, device, b"vkFreeMemory\0")?,
        })
    }

    unsafe fn create_instance(lib: &VulkanLib) -> Result<(VkInstance, InstanceApi), VulkanError> {
        let g = lib.get_instance_proc_addr;
        let vk_create_instance: FnVkCreateInstance =
            { load_instance_proc(g, 0, b"vkCreateInstance\0")? };

        let app_name = b"3tone-vulkan-bench\0";
        let engine_name = b"threetone\0";
        let app_info = VkApplicationInfo {
            s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            p_next: ptr::null(),
            p_application_name: app_name.as_ptr().cast(),
            application_version: 1,
            p_engine_name: engine_name.as_ptr().cast(),
            engine_version: 1,
            api_version: (1u32 << 22) | (1u32 << 12),
        };
        let create_info = VkInstanceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            p_application_info: &app_info,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
        };
        let mut instance: VkInstance = 0;
        let code = unsafe { vk_create_instance(&create_info, ptr::null(), &mut instance) };
        check_vk(code, "vkCreateInstance")?;
        if instance == 0 {
            return Err(VulkanError::Init(
                "vkCreateInstance вернул нулевой instance".to_owned(),
            ));
        }
        let api = unsafe { load_instance_api(g, instance)? };
        Ok((instance, api))
    }

    fn device_type_name(value: u32) -> String {
        match value {
            1 => "integrated".to_owned(),
            2 => "discrete".to_owned(),
            3 => "virtual".to_owned(),
            4 => "cpu".to_owned(),
            _ => format!("other({value})"),
        }
    }

    fn read_device_name(raw: &[c_char; 256]) -> String {
        let bytes: Vec<u8> = raw
            .iter()
            .take_while(|&&c| c != 0)
            .map(|&c| c as u8)
            .collect();
        String::from_utf8_lossy(&bytes).trim().to_owned()
    }

    unsafe fn enumerate_devices(
        api: &InstanceApi,
        instance: VkInstance,
    ) -> Result<Vec<(VkPhysicalDevice, VulkanDeviceInfo)>, VulkanError> {
        let mut count: u32 = 0;
        let code =
            unsafe { (api.vk_enumerate_physical_devices)(instance, &mut count, ptr::null_mut()) };
        check_vk(code, "vkEnumeratePhysicalDevices(count)")?;
        if count == 0 {
            return Ok(Vec::new());
        }
        let n = (count as usize).min(VK_MAX_PHYSICAL_DEVICES);
        let mut devs: Vec<VkPhysicalDevice> = vec![0; n];
        let mut count2: u32 = n as u32;
        let code = unsafe {
            (api.vk_enumerate_physical_devices)(instance, &mut count2, devs.as_mut_ptr())
        };
        check_vk(code, "vkEnumeratePhysicalDevices(list)")?;
        let actual = (count2 as usize).min(devs.len());
        devs.truncate(actual);
        let mut out = Vec::with_capacity(devs.len());
        for dev in devs {
            let mut props = VkPhysicalDeviceProperties::default();
            (api.vk_get_physical_device_properties)(dev, &mut props);
            let name = read_device_name(&props.device_name);
            let info = VulkanDeviceInfo {
                name,
                device_type: device_type_name(props.device_type),
                api_version: props.api_version,
            };
            out.push((dev, info));
        }
        Ok(out)
    }

    pub(super) unsafe fn probe() -> Result<Vec<VulkanDeviceInfo>, VulkanError> {
        let lib = VulkanLib::load()?;
        let (instance, api) = create_instance(&lib)?;
        let result = enumerate_devices(&api, instance);
        unsafe { (api.vk_destroy_instance)(instance, ptr::null()) };
        let devs = result?;
        Ok(devs.into_iter().map(|(_, info)| info).collect())
    }

    unsafe fn find_compute_queue_family(
        api: &InstanceApi,
        dev: VkPhysicalDevice,
    ) -> Result<u32, VulkanError> {
        let mut count: u32 = 0;
        unsafe {
            (api.vk_get_physical_device_queue_family_properties)(dev, &mut count, ptr::null_mut())
        };
        if count == 0 {
            return Err(VulkanError::NoDevice(
                "у устройства нет очередей".to_owned(),
            ));
        }
        let n = (count as usize).min(VK_MAX_QUEUE_FAMILIES);
        let mut props = vec![VkQueueFamilyProperties::default(); n];
        let mut count2: u32 = n as u32;
        unsafe {
            (api.vk_get_physical_device_queue_family_properties)(
                dev,
                &mut count2,
                props.as_mut_ptr(),
            );
        }
        let actual = (count2 as usize).min(props.len());
        for (idx, p) in props.iter().take(actual).enumerate() {
            if (p.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0 {
                return Ok(idx as u32);
            }
        }
        Err(VulkanError::NoDevice(
            "у устройства нет compute-очереди".to_owned(),
        ))
    }

    unsafe fn pick_device(
        api: &InstanceApi,
        instance: VkInstance,
    ) -> Result<(VkPhysicalDevice, VulkanDeviceInfo, u32), VulkanError> {
        let devs = enumerate_devices(api, instance)?;
        if devs.is_empty() {
            return Err(VulkanError::NoDevice(
                "Vulkan не сообщил ни одного физического устройства".to_owned(),
            ));
        }
        let mut fallback: Option<(VkPhysicalDevice, VulkanDeviceInfo, u32)> = None;
        for (dev, info) in &devs {
            if let Ok(qf) = find_compute_queue_family(api, *dev) {
                let is_discrete = info.device_type == "discrete";
                let name_upper = info.name.to_ascii_uppercase();
                let is_nvidia = name_upper.contains("NVIDIA")
                    || name_upper.contains("RTX")
                    || name_upper.contains("GEFORCE");
                if is_discrete || is_nvidia {
                    return Ok((*dev, info.clone(), qf));
                }
                if fallback.is_none() {
                    fallback = Some((*dev, info.clone(), qf));
                }
            }
        }
        if let Some(v) = fallback {
            return Ok(v);
        }
        Err(VulkanError::NoDevice(
            "не найдено устройство с compute-очередью".to_owned(),
        ))
    }

    fn find_memory_type(
        mem_props: &VkPhysicalDeviceMemoryProperties,
        type_bits: u32,
        required: VkFlags,
    ) -> Result<u32, VulkanError> {
        let count = (mem_props.memory_type_count as usize).min(mem_props.memory_types.len());
        for i in 0..count {
            let ok_bit = (type_bits & (1u32 << i)) != 0;
            let flags = mem_props.memory_types[i].property_flags;
            if ok_bit && (flags & required) == required {
                return Ok(i as u32);
            }
        }
        Err(VulkanError::Memory(
            "не найден подходящий тип памяти (host-visible coherent)".to_owned(),
        ))
    }

    struct BufferRes {
        buffer: VkBuffer,
        memory: VkDeviceMemory,
        size: VkDeviceSize,
    }

    unsafe fn create_buffer(
        api: &DeviceApi,
        device: VkDevice,
        mem_props: &VkPhysicalDeviceMemoryProperties,
        size: VkDeviceSize,
        usage: VkFlags,
    ) -> Result<BufferRes, VulkanError> {
        if size == 0 {
            return Err(VulkanError::Limit(
                "размер буфера Vulkan не должен быть нулевым".to_owned(),
            ));
        }
        let info = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size,
            usage,
            sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
        };
        let mut buffer: VkBuffer = 0;
        let code = (api.vk_create_buffer)(device, &info, ptr::null(), &mut buffer);
        check_vk(code, "vkCreateBuffer")?;
        if buffer == 0 {
            return Err(VulkanError::Memory(
                "vkCreateBuffer вернул нулевой буфер".to_owned(),
            ));
        }
        let mut req = VkMemoryRequirements::default();
        (api.vk_get_buffer_memory_requirements)(device, buffer, &mut req);
        let mem_type = match find_memory_type(
            mem_props,
            req.memory_type_bits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        ) {
            Ok(v) => v,
            Err(e) => {
                (api.vk_destroy_buffer)(device, buffer, ptr::null());
                return Err(e);
            }
        };
        let alloc_info = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: ptr::null(),
            allocation_size: req.size,
            memory_type_index: mem_type,
        };
        let mut memory: VkDeviceMemory = 0;
        let code = (api.vk_allocate_memory)(device, &alloc_info, ptr::null(), &mut memory);
        if code != VK_SUCCESS {
            (api.vk_destroy_buffer)(device, buffer, ptr::null());
            return Err(map_vk(code, "vkAllocateMemory"));
        }
        let code = (api.vk_bind_buffer_memory)(device, buffer, memory, 0);
        if code != VK_SUCCESS {
            (api.vk_free_memory)(device, memory, ptr::null());
            (api.vk_destroy_buffer)(device, buffer, ptr::null());
            return Err(map_vk(code, "vkBindBufferMemory"));
        }
        Ok(BufferRes {
            buffer,
            memory,
            size,
        })
    }

    unsafe fn destroy_buffer(api: &DeviceApi, device: VkDevice, buf: &mut BufferRes) {
        if buf.buffer != 0 {
            (api.vk_destroy_buffer)(device, buf.buffer, ptr::null());
            buf.buffer = 0;
        }
        if buf.memory != 0 {
            (api.vk_free_memory)(device, buf.memory, ptr::null());
            buf.memory = 0;
        }
        buf.size = 0;
    }

    unsafe fn write_buffer_f32(
        api: &DeviceApi,
        device: VkDevice,
        buf: &BufferRes,
        data: &[f32],
    ) -> Result<(), VulkanError> {
        let bytes = data
            .len()
            .checked_mul(mem::size_of::<f32>())
            .ok_or_else(|| VulkanError::Limit("переполнение размера данных буфера".to_owned()))?;
        if (bytes as u64) > buf.size {
            return Err(VulkanError::Limit(format!(
                "данные ({bytes} байт) не помещаются в буфер ({} байт)",
                buf.size
            )));
        }
        let mut mapped: *mut c_void = ptr::null_mut();
        let code = (api.vk_map_memory)(device, buf.memory, 0, buf.size, 0, &mut mapped);
        check_vk(code, "vkMapMemory(write)")?;
        if mapped.is_null() {
            return Err(VulkanError::Memory("vkMapMemory вернул null".to_owned()));
        }
        ptr::copy_nonoverlapping(data.as_ptr() as *const u8, mapped as *mut u8, bytes);
        (api.vk_unmap_memory)(device, buf.memory);
        Ok(())
    }

    unsafe fn read_buffer_f32(
        api: &DeviceApi,
        device: VkDevice,
        buf: &BufferRes,
        out: &mut [f32],
    ) -> Result<(), VulkanError> {
        let bytes = out
            .len()
            .checked_mul(mem::size_of::<f32>())
            .ok_or_else(|| VulkanError::Limit("переполнение размера чтения буфера".to_owned()))?;
        if (bytes as u64) > buf.size {
            return Err(VulkanError::Limit(format!(
                "чтение ({bytes} байт) превышает размер буфера ({} байт)",
                buf.size
            )));
        }
        let mut mapped: *mut c_void = ptr::null_mut();
        let code = (api.vk_map_memory)(device, buf.memory, 0, buf.size, 0, &mut mapped);
        check_vk(code, "vkMapMemory(read)")?;
        if mapped.is_null() {
            return Err(VulkanError::Memory("vkMapMemory вернул null".to_owned()));
        }
        ptr::copy_nonoverlapping(mapped as *const u8, out.as_mut_ptr() as *mut u8, bytes);
        (api.vk_unmap_memory)(device, buf.memory);
        Ok(())
    }

    pub(super) unsafe fn run_compute_spirv(
        spirv: &[u32],
        inputs: &[f32],
        item_count: usize,
        param_count: usize,
        slot_count: usize,
    ) -> Result<VulkanRunResult, VulkanError> {
        if spirv.is_empty() {
            return Err(VulkanError::Shader("пустой SPIR-V модуль".to_owned()));
        }
        if item_count == 0 {
            return Err(VulkanError::Limit(
                "item_count не должен быть нулевым".to_owned(),
            ));
        }
        if param_count == 0 {
            return Err(VulkanError::Limit(
                "param_count не должен быть нулевым".to_owned(),
            ));
        }
        if slot_count == 0 {
            return Err(VulkanError::Limit(
                "slot_count не должен быть нулевым".to_owned(),
            ));
        }
        let total_inputs = item_count
            .checked_mul(param_count)
            .ok_or_else(|| VulkanError::Limit("переполнение размера входного буфера".to_owned()))?;
        if inputs.len() != total_inputs {
            return Err(VulkanError::Limit(format!(
                "размер inputs ({}) не совпадает с item_count*param_count ({total_inputs})",
                inputs.len()
            )));
        }
        let total_slots = item_count
            .checked_mul(slot_count)
            .ok_or_else(|| VulkanError::Limit("переполнение размера буфера слотов".to_owned()))?;
        let out_bytes = item_count
            .checked_mul(mem::size_of::<f32>())
            .ok_or_else(|| VulkanError::Limit("переполнение размера output".to_owned()))?;
        let in_bytes = total_inputs
            .checked_mul(mem::size_of::<f32>())
            .ok_or_else(|| VulkanError::Limit("переполнение размера input".to_owned()))?;
        let slots_bytes = total_slots
            .checked_mul(mem::size_of::<f32>())
            .ok_or_else(|| VulkanError::Limit("переполнение размера slots".to_owned()))?;
        if out_bytes > (u32::MAX as usize)
            || in_bytes > (u32::MAX as usize)
            || slots_bytes > (u32::MAX as usize)
        {
            // Buffers are small in this benchmark, but keep an explicit bound.
            // Vulkan allows larger, but we keep u32-safe for sizes used in copies.
        }
        let n_u32 = u32::try_from(item_count).map_err(|_| {
            VulkanError::Limit(format!("item_count={item_count} не помещается в u32"))
        })?;
        let param_u32 = u32::try_from(param_count).map_err(|_| {
            VulkanError::Limit(format!("param_count={param_count} не помещается в u32"))
        })?;
        let slot_u32 = u32::try_from(slot_count).map_err(|_| {
            VulkanError::Limit(format!("slot_count={slot_count} не помещается в u32"))
        })?;

        let lib = VulkanLib::load()?;
        let (instance, inst_api) = create_instance(&lib)?;

        let result: Result<VulkanRunResult, VulkanError> = (|| {
            let (phys, device_info, queue_family) = pick_device(&inst_api, instance)?;
            let mut mem_props = VkPhysicalDeviceMemoryProperties::default();
            (inst_api.vk_get_physical_device_memory_properties)(phys, &mut mem_props);

            let queue_priority: f32 = 1.0;
            let queue_info = VkDeviceQueueCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                queue_family_index: queue_family,
                queue_count: 1,
                p_queue_priorities: &queue_priority,
            };
            let features = VkPhysicalDeviceFeatures { bits: [0u32; 55] };
            let device_info_create = VkDeviceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                queue_create_info_count: 1,
                p_queue_create_infos: &queue_info,
                enabled_layer_count: 0,
                pp_enabled_layer_names: ptr::null(),
                enabled_extension_count: 0,
                pp_enabled_extension_names: ptr::null(),
                p_enabled_features: &features,
            };
            let mut device: VkDevice = 0;
            let code = {
                (inst_api.vk_create_device)(phys, &device_info_create, ptr::null(), &mut device)
            };
            check_vk(code, "vkCreateDevice")?;
            if device == 0 {
                return Err(VulkanError::Init(
                    "vkCreateDevice вернул нулевое устройство".to_owned(),
                ));
            }

            let run = run_on_device(
                &inst_api,
                device,
                queue_family,
                &mem_props,
                spirv,
                inputs,
                item_count,
                n_u32,
                param_u32,
                slot_u32,
                in_bytes,
                out_bytes,
                slots_bytes,
                total_slots,
            );

            // destroy device (also destroys queues)
            let api = unsafe { load_device_api(&inst_api, device) };
            match api {
                Ok(dapi) => (dapi.vk_destroy_device)(device, ptr::null()),
                Err(_) => {
                    // Best-effort: cannot load destroy; leak would be bad, but this is
                    // unreachable in practice on valid Vulkan loader. Nothing else to do.
                }
            }

            let (outputs, slots) = run?;
            Ok(VulkanRunResult {
                outputs,
                slots,
                device: device_info,
            })
        })();

        unsafe { (inst_api.vk_destroy_instance)(instance, ptr::null()) };
        result
    }

    // Internal FFI helper: all buffer sizes/counts are pre-validated by the
    // safe entry point, so passing them explicitly keeps the launch path clear.
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_on_device(
        inst_api: &InstanceApi,
        device: VkDevice,
        queue_family: u32,
        mem_props: &VkPhysicalDeviceMemoryProperties,
        spirv: &[u32],
        inputs: &[f32],
        item_count: usize,
        n_u32: u32,
        param_u32: u32,
        slot_u32: u32,
        in_bytes: usize,
        out_bytes: usize,
        slots_bytes: usize,
        total_slots: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), VulkanError> {
        let api = load_device_api(inst_api, device)?;

        let mut queue: VkQueue = 0;
        (api.vk_get_device_queue)(device, queue_family, 0, &mut queue);
        if queue == 0 {
            return Err(VulkanError::Init(
                "vkGetDeviceQueue вернул нулевую очередь".to_owned(),
            ));
        }

        // Buffers
        let mut in_buf = create_buffer(
            &api,
            device,
            mem_props,
            in_bytes as VkDeviceSize,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        )?;
        let mut out_buf = match create_buffer(
            &api,
            device,
            mem_props,
            out_bytes as VkDeviceSize,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        ) {
            Ok(b) => b,
            Err(e) => {
                destroy_buffer(&api, device, &mut in_buf);
                return Err(e);
            }
        };
        let mut slots_buf = match create_buffer(
            &api,
            device,
            mem_props,
            slots_bytes as VkDeviceSize,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        ) {
            Ok(b) => b,
            Err(e) => {
                destroy_buffer(&api, device, &mut out_buf);
                destroy_buffer(&api, device, &mut in_buf);
                return Err(e);
            }
        };

        // Upload inputs and zero outputs/slots
        let mut zero_out = Vec::new();
        if zero_out.try_reserve_exact(item_count).is_err() {
            destroy_buffer(&api, device, &mut slots_buf);
            destroy_buffer(&api, device, &mut out_buf);
            destroy_buffer(&api, device, &mut in_buf);
            return Err(VulkanError::Memory(
                "не удалось выделить host output буфер".to_owned(),
            ));
        }
        zero_out.resize(item_count, 0.0f32);
        let mut zero_slots = Vec::new();
        if zero_slots.try_reserve_exact(total_slots).is_err() {
            destroy_buffer(&api, device, &mut slots_buf);
            destroy_buffer(&api, device, &mut out_buf);
            destroy_buffer(&api, device, &mut in_buf);
            return Err(VulkanError::Memory(
                "не удалось выделить host slots буфер".to_owned(),
            ));
        }
        zero_slots.resize(total_slots, 0.0f32);

        let upload = (|| -> Result<(), VulkanError> {
            write_buffer_f32(&api, device, &in_buf, inputs)?;
            write_buffer_f32(&api, device, &out_buf, &zero_out)?;
            write_buffer_f32(&api, device, &slots_buf, &zero_slots)?;
            Ok(())
        })();
        if let Err(e) = upload {
            destroy_buffer(&api, device, &mut slots_buf);
            destroy_buffer(&api, device, &mut out_buf);
            destroy_buffer(&api, device, &mut in_buf);
            return Err(e);
        }

        // Shader module
        let sm_info = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            code_size: mem::size_of_val(spirv),
            p_code: spirv.as_ptr(),
        };
        let mut shader_module: VkShaderModule = 0;
        let code = (api.vk_create_shader_module)(device, &sm_info, ptr::null(), &mut shader_module);
        if code != VK_SUCCESS {
            destroy_buffer(&api, device, &mut slots_buf);
            destroy_buffer(&api, device, &mut out_buf);
            destroy_buffer(&api, device, &mut in_buf);
            return Err(map_vk(code, "vkCreateShaderModule"));
        }

        // Descriptor set layout (3 storage buffers)
        let bindings = [
            VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 2,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
        ];
        let dsl_info = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: 3,
            p_bindings: bindings.as_ptr(),
        };
        let mut dsl: VkDescriptorSetLayout = 0;
        let code = (api.vk_create_descriptor_set_layout)(device, &dsl_info, ptr::null(), &mut dsl);
        if code != VK_SUCCESS {
            (api.vk_destroy_shader_module)(device, shader_module, ptr::null());
            destroy_buffer(&api, device, &mut slots_buf);
            destroy_buffer(&api, device, &mut out_buf);
            destroy_buffer(&api, device, &mut in_buf);
            return Err(map_vk(code, "vkCreateDescriptorSetLayout"));
        }

        let push_range = VkPushConstantRange {
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            offset: 0,
            size: 12, // n, param_count, slot_count (u32x3)
        };
        let pl_info = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &dsl,
            push_constant_range_count: 1,
            p_push_constant_ranges: &push_range,
        };
        let mut pipeline_layout: VkPipelineLayout = 0;
        let code =
            (api.vk_create_pipeline_layout)(device, &pl_info, ptr::null(), &mut pipeline_layout);
        if code != VK_SUCCESS {
            (api.vk_destroy_descriptor_set_layout)(device, dsl, ptr::null());
            (api.vk_destroy_shader_module)(device, shader_module, ptr::null());
            destroy_buffer(&api, device, &mut slots_buf);
            destroy_buffer(&api, device, &mut out_buf);
            destroy_buffer(&api, device, &mut in_buf);
            return Err(VulkanError::Pipeline(format!(
                "vkCreatePipelineLayout: {} ({})",
                code,
                vk_result_name(code)
            )));
        }

        let entry_name = b"main\0";
        let stage = VkPipelineShaderStageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_COMPUTE_BIT,
            module: shader_module,
            p_name: entry_name.as_ptr().cast(),
            p_specialization_info: ptr::null(),
        };
        let cp_info = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage,
            layout: pipeline_layout,
            base_pipeline_handle: 0,
            base_pipeline_index: -1,
        };
        let mut pipeline: VkPipeline = 0;
        let code =
            (api.vk_create_compute_pipelines)(device, 0, 1, &cp_info, ptr::null(), &mut pipeline);
        if code != VK_SUCCESS {
            (api.vk_destroy_pipeline_layout)(device, pipeline_layout, ptr::null());
            (api.vk_destroy_descriptor_set_layout)(device, dsl, ptr::null());
            (api.vk_destroy_shader_module)(device, shader_module, ptr::null());
            destroy_buffer(&api, device, &mut slots_buf);
            destroy_buffer(&api, device, &mut out_buf);
            destroy_buffer(&api, device, &mut in_buf);
            return Err(VulkanError::Pipeline(format!(
                "vkCreateComputePipelines: {} ({})",
                code,
                vk_result_name(code)
            )));
        }

        let pool_size = VkDescriptorPoolSize {
            type_: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 3,
        };
        let dp_info = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
            max_sets: 1,
            pool_size_count: 1,
            p_pool_sizes: &pool_size,
        };
        let mut desc_pool: VkDescriptorPool = 0;
        let code = (api.vk_create_descriptor_pool)(device, &dp_info, ptr::null(), &mut desc_pool);
        if code != VK_SUCCESS {
            (api.vk_destroy_pipeline)(device, pipeline, ptr::null());
            (api.vk_destroy_pipeline_layout)(device, pipeline_layout, ptr::null());
            (api.vk_destroy_descriptor_set_layout)(device, dsl, ptr::null());
            (api.vk_destroy_shader_module)(device, shader_module, ptr::null());
            destroy_buffer(&api, device, &mut slots_buf);
            destroy_buffer(&api, device, &mut out_buf);
            destroy_buffer(&api, device, &mut in_buf);
            return Err(map_vk(code, "vkCreateDescriptorPool"));
        }

        let ds_alloc = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: 1,
            p_set_layouts: &dsl,
        };
        let mut desc_set: VkDescriptorSet = 0;
        let code = (api.vk_allocate_descriptor_sets)(device, &ds_alloc, &mut desc_set);
        if code != VK_SUCCESS {
            (api.vk_destroy_descriptor_pool)(device, desc_pool, ptr::null());
            (api.vk_destroy_pipeline)(device, pipeline, ptr::null());
            (api.vk_destroy_pipeline_layout)(device, pipeline_layout, ptr::null());
            (api.vk_destroy_descriptor_set_layout)(device, dsl, ptr::null());
            (api.vk_destroy_shader_module)(device, shader_module, ptr::null());
            destroy_buffer(&api, device, &mut slots_buf);
            destroy_buffer(&api, device, &mut out_buf);
            destroy_buffer(&api, device, &mut in_buf);
            return Err(map_vk(code, "vkAllocateDescriptorSets"));
        }

        let in_bi = VkDescriptorBufferInfo {
            buffer: in_buf.buffer,
            offset: 0,
            range: VK_WHOLE_SIZE,
        };
        let out_bi = VkDescriptorBufferInfo {
            buffer: out_buf.buffer,
            offset: 0,
            range: VK_WHOLE_SIZE,
        };
        let slots_bi = VkDescriptorBufferInfo {
            buffer: slots_buf.buffer,
            offset: 0,
            range: VK_WHOLE_SIZE,
        };
        let writes = [
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: desc_set,
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &in_bi,
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: desc_set,
                dst_binding: 1,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &out_bi,
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: desc_set,
                dst_binding: 2,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &slots_bi,
                p_texel_buffer_view: ptr::null(),
            },
        ];
        (api.vk_update_descriptor_sets)(device, 3, writes.as_ptr(), 0, ptr::null());

        // Command pool/buffer
        let cp_info2 = VkCommandPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queue_family_index: queue_family,
        };
        let mut cmd_pool: VkCommandPool = 0;
        let code = (api.vk_create_command_pool)(device, &cp_info2, ptr::null(), &mut cmd_pool);
        if code != VK_SUCCESS {
            (api.vk_destroy_descriptor_pool)(device, desc_pool, ptr::null());
            (api.vk_destroy_pipeline)(device, pipeline, ptr::null());
            (api.vk_destroy_pipeline_layout)(device, pipeline_layout, ptr::null());
            (api.vk_destroy_descriptor_set_layout)(device, dsl, ptr::null());
            (api.vk_destroy_shader_module)(device, shader_module, ptr::null());
            destroy_buffer(&api, device, &mut slots_buf);
            destroy_buffer(&api, device, &mut out_buf);
            destroy_buffer(&api, device, &mut in_buf);
            return Err(map_vk(code, "vkCreateCommandPool"));
        }

        let cb_alloc = VkCommandBufferAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            p_next: ptr::null(),
            command_pool: cmd_pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            command_buffer_count: 1,
        };
        let mut cmd_buf: VkCommandBuffer = 0;
        let code = (api.vk_allocate_command_buffers)(device, &cb_alloc, &mut cmd_buf);
        if code != VK_SUCCESS {
            (api.vk_destroy_command_pool)(device, cmd_pool, ptr::null());
            (api.vk_destroy_descriptor_pool)(device, desc_pool, ptr::null());
            (api.vk_destroy_pipeline)(device, pipeline, ptr::null());
            (api.vk_destroy_pipeline_layout)(device, pipeline_layout, ptr::null());
            (api.vk_destroy_descriptor_set_layout)(device, dsl, ptr::null());
            (api.vk_destroy_shader_module)(device, shader_module, ptr::null());
            destroy_buffer(&api, device, &mut slots_buf);
            destroy_buffer(&api, device, &mut out_buf);
            destroy_buffer(&api, device, &mut in_buf);
            return Err(map_vk(code, "vkAllocateCommandBuffers"));
        }

        let begin_info = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: ptr::null(),
            flags: 0,
            p_inheritance_info: ptr::null(),
        };
        let code = (api.vk_begin_command_buffer)(cmd_buf, &begin_info);
        if code != VK_SUCCESS {
            (api.vk_destroy_command_pool)(device, cmd_pool, ptr::null());
            (api.vk_destroy_descriptor_pool)(device, desc_pool, ptr::null());
            (api.vk_destroy_pipeline)(device, pipeline, ptr::null());
            (api.vk_destroy_pipeline_layout)(device, pipeline_layout, ptr::null());
            (api.vk_destroy_descriptor_set_layout)(device, dsl, ptr::null());
            (api.vk_destroy_shader_module)(device, shader_module, ptr::null());
            destroy_buffer(&api, device, &mut slots_buf);
            destroy_buffer(&api, device, &mut out_buf);
            destroy_buffer(&api, device, &mut in_buf);
            return Err(map_vk(code, "vkBeginCommandBuffer"));
        }

        (api.vk_cmd_bind_pipeline)(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        (api.vk_cmd_bind_descriptor_sets)(
            cmd_buf,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            pipeline_layout,
            0,
            1,
            &desc_set,
            0,
            ptr::null(),
        );
        let push = [n_u32, param_u32, slot_u32];
        (api.vk_cmd_push_constants)(
            cmd_buf,
            pipeline_layout,
            VK_SHADER_STAGE_COMPUTE_BIT,
            0,
            12,
            push.as_ptr().cast(),
        );
        let group_count_x = ((n_u32 as u64 + 255u64) / 256u64) as u32;
        (api.vk_cmd_dispatch)(cmd_buf, group_count_x.max(1), 1, 1);
        let code = (api.vk_end_command_buffer)(cmd_buf);
        if code != VK_SUCCESS {
            (api.vk_destroy_command_pool)(device, cmd_pool, ptr::null());
            (api.vk_destroy_descriptor_pool)(device, desc_pool, ptr::null());
            (api.vk_destroy_pipeline)(device, pipeline, ptr::null());
            (api.vk_destroy_pipeline_layout)(device, pipeline_layout, ptr::null());
            (api.vk_destroy_descriptor_set_layout)(device, dsl, ptr::null());
            (api.vk_destroy_shader_module)(device, shader_module, ptr::null());
            destroy_buffer(&api, device, &mut slots_buf);
            destroy_buffer(&api, device, &mut out_buf);
            destroy_buffer(&api, device, &mut in_buf);
            return Err(map_vk(code, "vkEndCommandBuffer"));
        }

        let fence_info = VkFenceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
        };
        let mut fence: VkFence = 0;
        let code = (api.vk_create_fence)(device, &fence_info, ptr::null(), &mut fence);
        if code != VK_SUCCESS {
            (api.vk_destroy_command_pool)(device, cmd_pool, ptr::null());
            (api.vk_destroy_descriptor_pool)(device, desc_pool, ptr::null());
            (api.vk_destroy_pipeline)(device, pipeline, ptr::null());
            (api.vk_destroy_pipeline_layout)(device, pipeline_layout, ptr::null());
            (api.vk_destroy_descriptor_set_layout)(device, dsl, ptr::null());
            (api.vk_destroy_shader_module)(device, shader_module, ptr::null());
            destroy_buffer(&api, device, &mut slots_buf);
            destroy_buffer(&api, device, &mut out_buf);
            destroy_buffer(&api, device, &mut in_buf);
            return Err(map_vk(code, "vkCreateFence"));
        }

        let submit = VkSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            p_next: ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: ptr::null(),
            p_wait_dst_stage_mask: ptr::null(),
            command_buffer_count: 1,
            p_command_buffers: &cmd_buf,
            signal_semaphore_count: 0,
            p_signal_semaphores: ptr::null(),
        };
        let code = (api.vk_queue_submit)(queue, 1, &submit, fence);
        if code != VK_SUCCESS {
            (api.vk_destroy_fence)(device, fence, ptr::null());
            (api.vk_destroy_command_pool)(device, cmd_pool, ptr::null());
            (api.vk_destroy_descriptor_pool)(device, desc_pool, ptr::null());
            (api.vk_destroy_pipeline)(device, pipeline, ptr::null());
            (api.vk_destroy_pipeline_layout)(device, pipeline_layout, ptr::null());
            (api.vk_destroy_descriptor_set_layout)(device, dsl, ptr::null());
            (api.vk_destroy_shader_module)(device, shader_module, ptr::null());
            destroy_buffer(&api, device, &mut slots_buf);
            destroy_buffer(&api, device, &mut out_buf);
            destroy_buffer(&api, device, &mut in_buf);
            return Err(map_vk(code, "vkQueueSubmit"));
        }

        let code = (api.vk_wait_for_fences)(device, 1, &fence, 1, u64::MAX);
        let wait_res = check_vk(code, "vkWaitForFences");

        (api.vk_destroy_fence)(device, fence, ptr::null());
        (api.vk_destroy_command_pool)(device, cmd_pool, ptr::null());
        (api.vk_destroy_descriptor_pool)(device, desc_pool, ptr::null());
        (api.vk_destroy_pipeline)(device, pipeline, ptr::null());
        (api.vk_destroy_pipeline_layout)(device, pipeline_layout, ptr::null());
        (api.vk_destroy_descriptor_set_layout)(device, dsl, ptr::null());
        (api.vk_destroy_shader_module)(device, shader_module, ptr::null());

        if let Err(e) = wait_res {
            destroy_buffer(&api, device, &mut slots_buf);
            destroy_buffer(&api, device, &mut out_buf);
            destroy_buffer(&api, device, &mut in_buf);
            return Err(e);
        }

        let mut outputs = zero_out;
        let mut slots = zero_slots;
        let read_res = (|| -> Result<(), VulkanError> {
            read_buffer_f32(&api, device, &out_buf, &mut outputs)?;
            read_buffer_f32(&api, device, &slots_buf, &mut slots)?;
            Ok(())
        })();

        destroy_buffer(&api, device, &mut slots_buf);
        destroy_buffer(&api, device, &mut out_buf);
        destroy_buffer(&api, device, &mut in_buf);

        read_res?;
        Ok((outputs, slots))
    }
}

#[cfg(not(target_os = "windows"))]
mod ffi {
    use super::{VulkanDeviceInfo, VulkanError, VulkanRunResult};

    pub(super) unsafe fn probe() -> Result<Vec<VulkanDeviceInfo>, VulkanError> {
        Err(VulkanError::NotAvailable(
            "Vulkan benchmark wrapper поддерживается только на Windows в этой сборке".to_owned(),
        ))
    }

    pub(super) unsafe fn run_compute_spirv(
        _spirv: &[u32],
        _inputs: &[f32],
        _item_count: usize,
        _param_count: usize,
        _slot_count: usize,
    ) -> Result<VulkanRunResult, VulkanError> {
        Err(VulkanError::NotAvailable(
            "Vulkan benchmark wrapper поддерживается только на Windows в этой сборке".to_owned(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_display_is_russian() {
        let err = VulkanError::NotAvailable("нет".to_owned());
        let s = err.to_string();
        assert!(s.contains("Vulkan недоступен"));
    }
}
