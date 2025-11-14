#include <cstdint>
#include <climits>
#include <cstddef>
#include <cstring>
#include <vector>
#include <array>
#include <iostream>
#include <fstream>
#include <cmath>
#include <algorithm>

#include <veekay/veekay.hpp>

#include <vulkan/vulkan_core.h>
#include <imgui.h>
#include <lodepng.h>

namespace {

constexpr uint32_t max_models = 1024;
constexpr uint32_t max_point_lights = 32;
constexpr uint32_t max_spot_lights = 16;
constexpr float camera_mouse_sensitivity = 0.0025f;
constexpr float camera_move_speed = 3.0f;
constexpr veekay::vec3 world_up{0.0f, 1.0f, 0.0f};

float toRadians(float degrees);

struct Material {
	veekay::vec3 albedo_color{1.0f, 1.0f, 1.0f};
	veekay::vec3 specular_color{1.0f, 1.0f, 1.0f};
	float shininess = 32.0f;
};

struct Vertex {
	veekay::vec3 position;
	veekay::vec3 normal;
	veekay::vec2 uv;
	// NOTE: You can add more attributes
};

struct SceneUniforms {
	veekay::mat4 view_projection;
	veekay::mat4 view;
	veekay::vec4 camera_position;
	veekay::vec4 ambient_color; // .w = intensity
	veekay::vec4 directional_direction_intensity;
	veekay::vec4 directional_color; // .w unused
	veekay::vec4 light_counts; // x = point, y = spot
};

struct ModelUniforms {
	veekay::mat4 model;
	veekay::vec4 albedo_color;
	veekay::vec4 specular_color;
	veekay::vec4 material_params; // x = shininess
};

struct Mesh {
	veekay::graphics::Buffer* vertex_buffer;
	veekay::graphics::Buffer* index_buffer;
	uint32_t indices;
};

struct Transform {
	veekay::vec3 position = {};
	veekay::vec3 scale = {1.0f, 1.0f, 1.0f};
	veekay::vec3 rotation = {};

	// NOTE: Model matrix (translation, rotation and scaling)
	veekay::mat4 matrix() const;
};

struct Model {
	Mesh mesh;
	Transform transform;
	Material material;
};

struct AmbientLight {
	veekay::vec3 color{0.05f, 0.05f, 0.05f};
	float intensity = 0.2f;
};

struct DirectionalLight {
	veekay::vec3 direction = veekay::vec3{0.0f, -1.0f, 0.5f};
	float intensity = 1.0f;
	veekay::vec3 color{1.0f, 1.0f, 1.0f};
};

struct PointLight {
	veekay::vec3 position;
	float intensity = 8.0f;
	veekay::vec3 color{1.0f, 0.9f, 0.7f};
	float radius = 5.0f;
	bool enabled = true;
};

struct SpotLight {
	veekay::vec3 position;
	float intensity = 10.0f;
	veekay::vec3 direction{0.0f, -1.0f, 0.0f};
	float inner_angle = toRadians(20.0f);
	veekay::vec3 color{0.6f, 0.7f, 1.0f};
	float outer_angle = toRadians(30.0f);
	float radius = 8.0f;
	bool enabled = true;
};

struct CameraState {
	veekay::vec3 position;
	veekay::vec3 rotation;
};

struct alignas(16) GpuPointLight {
	veekay::vec4 position_intensity;
	veekay::vec4 color_radius;
};

struct alignas(16) GpuSpotLight {
	veekay::vec4 position_radius;
	veekay::vec4 direction_cos;
	veekay::vec4 color_falloff;
};

struct Camera {
	constexpr static float default_fov = 60.0f;
	constexpr static float default_near_plane = 0.01f;
	constexpr static float default_far_plane = 100.0f;

	enum class Mode {
		LookAt = 0,
		Transform = 1,
	};

	veekay::vec3 position = {};
	veekay::vec3 rotation = {};

	float fov = default_fov;
	float near_plane = default_near_plane;
	float far_plane = default_far_plane;
	Mode mode = Mode::LookAt;

	CameraState saved_state{};
	bool has_saved_state = false;
	std::array<CameraState, 2> mode_state{};
	std::array<bool, 2> mode_state_valid{false, false};

	// NOTE: View matrix of camera (inverse of a transform)
	veekay::mat4 view() const;

	// NOTE: View and projection composition
	veekay::mat4 view_projection(float aspect_ratio) const;

	veekay::mat4 transformView() const;

	void saveSnapshot();
	bool restoreSnapshot();
	void setMode(Mode new_mode);
	CameraState currentState() const { return {position, rotation}; }
	void storeCurrentModeState();
	void restoreStateForMode(Mode target_mode);
	veekay::vec3 forward() const;
};

// NOTE: Scene objects
inline namespace {
	Camera camera{
		.position = {0.0f, -0.5f, -3.0f}
	};

	std::vector<Model> models;
	AmbientLight ambient_light{};
	DirectionalLight directional_light{};
	std::vector<PointLight> point_lights;
	std::vector<SpotLight> spot_lights;
}

// NOTE: Vulkan objects
inline namespace {
	VkShaderModule vertex_shader_module;
	VkShaderModule fragment_shader_module;

	VkDescriptorPool descriptor_pool;
	VkDescriptorSetLayout descriptor_set_layout;
	VkDescriptorSet descriptor_set;

	VkPipelineLayout pipeline_layout;
	VkPipeline pipeline;

	veekay::graphics::Buffer* scene_uniforms_buffer;
	veekay::graphics::Buffer* model_uniforms_buffer;
	veekay::graphics::Buffer* point_lights_buffer;
	veekay::graphics::Buffer* spot_lights_buffer;

	Mesh plane_mesh;
	Mesh cube_mesh;

	veekay::graphics::Texture* missing_texture;
	VkSampler missing_texture_sampler;

	veekay::graphics::Texture* texture;
	VkSampler texture_sampler;
}

float toRadians(float degrees) {
	return degrees * float(M_PI) / 180.0f;
}

veekay::vec3 normalizedOrDefault(const veekay::vec3& vector,
                                 const veekay::vec3& fallback) {
	const float len_sq = veekay::vec3::squaredLength(vector);
	if (len_sq < 1e-6f) {
		return fallback;
	}

	return veekay::vec3::normalized(vector);
}

veekay::mat4 composeRotationMatrix(const veekay::vec3& rotation) {
	auto rx = veekay::mat4::rotation({1.0f, 0.0f, 0.0f}, rotation.x);
	auto ry = veekay::mat4::rotation({0.0f, 1.0f, 0.0f}, rotation.y);
	auto rz = veekay::mat4::rotation({0.0f, 0.0f, 1.0f}, rotation.z);

	return rz * ry * rx;
}

veekay::mat4 makeLookAtMatrix(const veekay::vec3& eye,
                              const veekay::vec3& target,
                              const veekay::vec3& up) {
	const veekay::vec3 f = normalizedOrDefault(target - eye, {0.0f, 0.0f, 1.0f});
	const veekay::vec3 s = normalizedOrDefault(veekay::vec3::cross(f, up), {1.0f, 0.0f, 0.0f});
	const veekay::vec3 u = veekay::vec3::cross(s, f);

	veekay::mat4 result = veekay::mat4::identity();

	result[0][0] = s.x; result[1][0] = s.y; result[2][0] = s.z;
	result[0][1] = u.x; result[1][1] = u.y; result[2][1] = u.z;
	result[0][2] = -f.x; result[1][2] = -f.y; result[2][2] = -f.z;

	result[3][0] = -veekay::vec3::dot(s, eye);
	result[3][1] = -veekay::vec3::dot(u, eye);
	result[3][2] = veekay::vec3::dot(f, eye);
	result[3][3] = 1.0f;

	return result;
}

veekay::mat4 Transform::matrix() const {
	auto translation = veekay::mat4::translation(position);
	auto rotation_matrix = composeRotationMatrix(rotation);
	auto scale_matrix = veekay::mat4::scaling(scale);

	return translation * rotation_matrix * scale_matrix;
}

veekay::mat4 Camera::view() const {
	if (mode == Mode::LookAt) {
		const veekay::vec3 front = forward();
		return makeLookAtMatrix(position, position + front, world_up);
	}

	return transformView();
}

veekay::mat4 Camera::transformView() const {
	const veekay::mat4 rotation_matrix = composeRotationMatrix(rotation);
	const veekay::mat4 inverse_rotation = veekay::mat4::transpose(rotation_matrix);
	const veekay::mat4 translation = veekay::mat4::translation(-position);

	return inverse_rotation * translation;
}

veekay::mat4 Camera::view_projection(float aspect_ratio) const {
	auto projection = veekay::mat4::projection(fov, aspect_ratio, near_plane, far_plane);

	return view() * projection;
}

void Camera::saveSnapshot() {
	saved_state = currentState();
	has_saved_state = true;
}

bool Camera::restoreSnapshot() {
	if (!has_saved_state) {
		return false;
	}

	position = saved_state.position;
	rotation = saved_state.rotation;
	return true;
}

void Camera::storeCurrentModeState() {
	size_t index = static_cast<size_t>(mode);
	mode_state[index] = currentState();
	mode_state_valid[index] = true;
}

void Camera::restoreStateForMode(Mode target_mode) {
	size_t index = static_cast<size_t>(target_mode);
	if (!mode_state_valid[index]) {
		return;
	}

	position = mode_state[index].position;
	rotation = mode_state[index].rotation;
}

void Camera::setMode(Mode new_mode) {
	if (mode == new_mode) {
		return;
	}

	storeCurrentModeState();
	mode = new_mode;
	restoreStateForMode(mode);
}

veekay::vec3 Camera::forward() const {
	const float cos_pitch = std::cos(rotation.x);
	veekay::vec3 direction{
		cos_pitch * std::sin(rotation.y),
		std::sin(rotation.x),
		cos_pitch * std::cos(rotation.y)
	};

	return normalizedOrDefault(direction, {0.0f, 0.0f, 1.0f});
}

// NOTE: Loads shader byte code from file
// NOTE: Your shaders are compiled via CMake with this code too, look it up
VkShaderModule loadShaderModule(const char* path) {
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	size_t size = file.tellg();
	std::vector<uint32_t> buffer(size / sizeof(uint32_t));
	file.seekg(0);
	file.read(reinterpret_cast<char*>(buffer.data()), size);
	file.close();

	VkShaderModuleCreateInfo info{
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = size,
		.pCode = buffer.data(),
	};

	VkShaderModule result;
	if (vkCreateShaderModule(veekay::app.vk_device, &
	                         info, nullptr, &result) != VK_SUCCESS) {
		return nullptr;
	}

	return result;
}

void initialize(VkCommandBuffer cmd) {
	VkDevice& device = veekay::app.vk_device;
	VkPhysicalDevice& physical_device = veekay::app.vk_physical_device;

	{ // NOTE: Build graphics pipeline
		vertex_shader_module = loadShaderModule("./shaders/shader.vert.spv");
		if (!vertex_shader_module) {
			std::cerr << "Failed to load Vulkan vertex shader from file\n";
			veekay::app.running = false;
			return;
		}

		fragment_shader_module = loadShaderModule("./shaders/shader.frag.spv");
		if (!fragment_shader_module) {
			std::cerr << "Failed to load Vulkan fragment shader from file\n";
			veekay::app.running = false;
			return;
		}

		VkPipelineShaderStageCreateInfo stage_infos[2];

		// NOTE: Vertex shader stage
		stage_infos[0] = VkPipelineShaderStageCreateInfo{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vertex_shader_module,
			.pName = "main",
		};

		// NOTE: Fragment shader stage
		stage_infos[1] = VkPipelineShaderStageCreateInfo{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = fragment_shader_module,
			.pName = "main",
		};

		// NOTE: How many bytes does a vertex take?
		VkVertexInputBindingDescription buffer_binding{
			.binding = 0,
			.stride = sizeof(Vertex),
			.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
		};

		// NOTE: Declare vertex attributes
		VkVertexInputAttributeDescription attributes[] = {
			{
				.location = 0, // NOTE: First attribute
				.binding = 0, // NOTE: First vertex buffer
				.format = VK_FORMAT_R32G32B32_SFLOAT, // NOTE: 3-component vector of floats
				.offset = offsetof(Vertex, position), // NOTE: Offset of "position" field in a Vertex struct
			},
			{
				.location = 1,
				.binding = 0,
				.format = VK_FORMAT_R32G32B32_SFLOAT,
				.offset = offsetof(Vertex, normal),
			},
			{
				.location = 2,
				.binding = 0,
				.format = VK_FORMAT_R32G32_SFLOAT,
				.offset = offsetof(Vertex, uv),
			},
		};

		// NOTE: Describe inputs
		VkPipelineVertexInputStateCreateInfo input_state_info{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
			.vertexBindingDescriptionCount = 1,
			.pVertexBindingDescriptions = &buffer_binding,
			.vertexAttributeDescriptionCount = sizeof(attributes) / sizeof(attributes[0]),
			.pVertexAttributeDescriptions = attributes,
		};

		// NOTE: Every three vertices make up a triangle,
		//       so our vertex buffer contains a "list of triangles"
		VkPipelineInputAssemblyStateCreateInfo assembly_state_info{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
			.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
		};

		// NOTE: Declare clockwise triangle order as front-facing
		//       Discard triangles that are facing away
		//       Fill triangles, don't draw lines instaed
		VkPipelineRasterizationStateCreateInfo raster_info{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
			.polygonMode = VK_POLYGON_MODE_FILL,
			.cullMode = VK_CULL_MODE_BACK_BIT,
			.frontFace = VK_FRONT_FACE_CLOCKWISE,
			.lineWidth = 1.0f,
		};

		// NOTE: Use 1 sample per pixel
		VkPipelineMultisampleStateCreateInfo sample_info{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
			.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
			.sampleShadingEnable = false,
			.minSampleShading = 1.0f,
		};

		VkViewport viewport{
			.x = 0.0f,
			.y = 0.0f,
			.width = static_cast<float>(veekay::app.window_width),
			.height = static_cast<float>(veekay::app.window_height),
			.minDepth = 0.0f,
			.maxDepth = 1.0f,
		};

		VkRect2D scissor{
			.offset = {0, 0},
			.extent = {veekay::app.window_width, veekay::app.window_height},
		};

		// NOTE: Let rasterizer draw on the entire window
		VkPipelineViewportStateCreateInfo viewport_info{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,

			.viewportCount = 1,
			.pViewports = &viewport,

			.scissorCount = 1,
			.pScissors = &scissor,
		};

		// NOTE: Let rasterizer perform depth-testing and overwrite depth values on condition pass
		VkPipelineDepthStencilStateCreateInfo depth_info{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
			.depthTestEnable = true,
			.depthWriteEnable = true,
			.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
		};

		// NOTE: Let fragment shader write all the color channels
		VkPipelineColorBlendAttachmentState attachment_info{
			.colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
			                  VK_COLOR_COMPONENT_G_BIT |
			                  VK_COLOR_COMPONENT_B_BIT |
			                  VK_COLOR_COMPONENT_A_BIT,
		};

		// NOTE: Let rasterizer just copy resulting pixels onto a buffer, don't blend
		VkPipelineColorBlendStateCreateInfo blend_info{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,

			.logicOpEnable = false,
			.logicOp = VK_LOGIC_OP_COPY,

			.attachmentCount = 1,
			.pAttachments = &attachment_info
		};

		{
			VkDescriptorPoolSize pools[] = {
				{
					.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
					.descriptorCount = 8,
				},
				{
					.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
					.descriptorCount = 8,
				},
				{
					.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
					.descriptorCount = 8,
				},
				{
					.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
					.descriptorCount = 8,
				}
			};
			
			VkDescriptorPoolCreateInfo info{
				.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
				.maxSets = 1,
				.poolSizeCount = sizeof(pools) / sizeof(pools[0]),
				.pPoolSizes = pools,
			};

			if (vkCreateDescriptorPool(device, &info, nullptr,
			                           &descriptor_pool) != VK_SUCCESS) {
				std::cerr << "Failed to create Vulkan descriptor pool\n";
				veekay::app.running = false;
				return;
			}
		}

		// NOTE: Descriptor set layout specification
		{
			VkDescriptorSetLayoutBinding bindings[] = {
				{
					.binding = 0,
					.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
					.descriptorCount = 1,
					.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
				},
				{
					.binding = 1,
					.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
					.descriptorCount = 1,
					.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
				},
				{
					.binding = 2,
					.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
					.descriptorCount = 1,
					.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
				},
				{
					.binding = 3,
					.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
					.descriptorCount = 1,
					.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
				},
			};

			VkDescriptorSetLayoutCreateInfo info{
				.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
				.bindingCount = sizeof(bindings) / sizeof(bindings[0]),
				.pBindings = bindings,
			};

			if (vkCreateDescriptorSetLayout(device, &info, nullptr,
			                                &descriptor_set_layout) != VK_SUCCESS) {
				std::cerr << "Failed to create Vulkan descriptor set layout\n";
				veekay::app.running = false;
				return;
			}
		}

		{
			VkDescriptorSetAllocateInfo info{
				.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
				.descriptorPool = descriptor_pool,
				.descriptorSetCount = 1,
				.pSetLayouts = &descriptor_set_layout,
			};

			if (vkAllocateDescriptorSets(device, &info, &descriptor_set) != VK_SUCCESS) {
				std::cerr << "Failed to create Vulkan descriptor set\n";
				veekay::app.running = false;
				return;
			}
		}

		// NOTE: Declare external data sources, only push constants this time
		VkPipelineLayoutCreateInfo layout_info{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			.setLayoutCount = 1,
			.pSetLayouts = &descriptor_set_layout,
		};

		// NOTE: Create pipeline layout
		if (vkCreatePipelineLayout(device, &layout_info,
		                           nullptr, &pipeline_layout) != VK_SUCCESS) {
			std::cerr << "Failed to create Vulkan pipeline layout\n";
			veekay::app.running = false;
			return;
		}
		
		VkGraphicsPipelineCreateInfo info{
			.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
			.stageCount = 2,
			.pStages = stage_infos,
			.pVertexInputState = &input_state_info,
			.pInputAssemblyState = &assembly_state_info,
			.pViewportState = &viewport_info,
			.pRasterizationState = &raster_info,
			.pMultisampleState = &sample_info,
			.pDepthStencilState = &depth_info,
			.pColorBlendState = &blend_info,
			.layout = pipeline_layout,
			.renderPass = veekay::app.vk_render_pass,
		};

		// NOTE: Create graphics pipeline
		if (vkCreateGraphicsPipelines(device, nullptr,
		                              1, &info, nullptr, &pipeline) != VK_SUCCESS) {
			std::cerr << "Failed to create Vulkan pipeline\n";
			veekay::app.running = false;
			return;
		}
	}

	scene_uniforms_buffer = new veekay::graphics::Buffer(
		sizeof(SceneUniforms),
		nullptr,
		VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);

	model_uniforms_buffer = new veekay::graphics::Buffer(
		max_models * veekay::graphics::Buffer::structureAlignment(sizeof(ModelUniforms)),
		nullptr,
		VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);

	point_lights_buffer = new veekay::graphics::Buffer(
		sizeof(GpuPointLight) * max_point_lights,
		nullptr,
		VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

	spot_lights_buffer = new veekay::graphics::Buffer(
		sizeof(GpuSpotLight) * max_spot_lights,
		nullptr,
		VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

	// NOTE: This texture and sampler is used when texture could not be loaded
	{
		VkSamplerCreateInfo info{
			.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
			.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		};

		if (vkCreateSampler(device, &info, nullptr, &missing_texture_sampler) != VK_SUCCESS) {
			std::cerr << "Failed to create Vulkan texture sampler\n";
			veekay::app.running = false;
			return;
		}

		uint32_t pixels[] = {
			0xff000000, 0xffff00ff,
			0xffff00ff, 0xff000000,
		};

		missing_texture = new veekay::graphics::Texture(cmd, 2, 2,
		                                                VK_FORMAT_B8G8R8A8_UNORM,
		                                                pixels);
	}

	{
		const VkDeviceSize point_storage_size = sizeof(GpuPointLight) * max_point_lights;
		const VkDeviceSize spot_storage_size = sizeof(GpuSpotLight) * max_spot_lights;

		VkDescriptorBufferInfo buffer_infos[] = {
			{
				.buffer = scene_uniforms_buffer->buffer,
				.offset = 0,
				.range = sizeof(SceneUniforms),
			},
			{
				.buffer = model_uniforms_buffer->buffer,
				.offset = 0,
				.range = sizeof(ModelUniforms),
			},
			{
				.buffer = point_lights_buffer->buffer,
				.offset = 0,
				.range = point_storage_size,
			},
			{
				.buffer = spot_lights_buffer->buffer,
				.offset = 0,
				.range = spot_storage_size,
			},
		};

		VkWriteDescriptorSet write_infos[] = {
			{
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = descriptor_set,
				.dstBinding = 0,
				.dstArrayElement = 0,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
				.pBufferInfo = &buffer_infos[0],
			},
			{
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = descriptor_set,
				.dstBinding = 1,
				.dstArrayElement = 0,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
				.pBufferInfo = &buffer_infos[1],
			},
			{
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = descriptor_set,
				.dstBinding = 2,
				.dstArrayElement = 0,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
				.pBufferInfo = &buffer_infos[2],
			},
			{
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = descriptor_set,
				.dstBinding = 3,
				.dstArrayElement = 0,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
				.pBufferInfo = &buffer_infos[3],
			},
		};

		vkUpdateDescriptorSets(device, sizeof(write_infos) / sizeof(write_infos[0]),
		                       write_infos, 0, nullptr);
	}

	// NOTE: Plane mesh initialization
	{
		// (v0)------(v1)
		//  |  \       |
		//  |   `--,   |
		//  |       \  |
		// (v3)------(v2)
		std::vector<Vertex> vertices = {
			{{-5.0f, 0.0f, 5.0f}, {0.0f, -1.0f, 0.0f}, {0.0f, 0.0f}},
			{{5.0f, 0.0f, 5.0f}, {0.0f, -1.0f, 0.0f}, {1.0f, 0.0f}},
			{{5.0f, 0.0f, -5.0f}, {0.0f, -1.0f, 0.0f}, {1.0f, 1.0f}},
			{{-5.0f, 0.0f, -5.0f}, {0.0f, -1.0f, 0.0f}, {0.0f, 1.0f}},
		};

		std::vector<uint32_t> indices = {
			0, 1, 2, 2, 3, 0
		};

		plane_mesh.vertex_buffer = new veekay::graphics::Buffer(
			vertices.size() * sizeof(Vertex), vertices.data(),
			VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);

		plane_mesh.index_buffer = new veekay::graphics::Buffer(
			indices.size() * sizeof(uint32_t), indices.data(),
			VK_BUFFER_USAGE_INDEX_BUFFER_BIT);

		plane_mesh.indices = uint32_t(indices.size());
	}

	// NOTE: Cube mesh initialization
	{
		std::vector<Vertex> vertices = {
			{{-0.5f, -0.5f, -0.5f}, {0.0f, 0.0f, -1.0f}, {0.0f, 0.0f}},
			{{+0.5f, -0.5f, -0.5f}, {0.0f, 0.0f, -1.0f}, {1.0f, 0.0f}},
			{{+0.5f, +0.5f, -0.5f}, {0.0f, 0.0f, -1.0f}, {1.0f, 1.0f}},
			{{-0.5f, +0.5f, -0.5f}, {0.0f, 0.0f, -1.0f}, {0.0f, 1.0f}},

			{{+0.5f, -0.5f, -0.5f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f}},
			{{+0.5f, -0.5f, +0.5f}, {1.0f, 0.0f, 0.0f}, {1.0f, 0.0f}},
			{{+0.5f, +0.5f, +0.5f}, {1.0f, 0.0f, 0.0f}, {1.0f, 1.0f}},
			{{+0.5f, +0.5f, -0.5f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f}},

			{{+0.5f, -0.5f, +0.5f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f}},
			{{-0.5f, -0.5f, +0.5f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f}},
			{{-0.5f, +0.5f, +0.5f}, {0.0f, 0.0f, 1.0f}, {1.0f, 1.0f}},
			{{+0.5f, +0.5f, +0.5f}, {0.0f, 0.0f, 1.0f}, {0.0f, 1.0f}},

			{{-0.5f, -0.5f, +0.5f}, {-1.0f, 0.0f, 0.0f}, {0.0f, 0.0f}},
			{{-0.5f, -0.5f, -0.5f}, {-1.0f, 0.0f, 0.0f}, {1.0f, 0.0f}},
			{{-0.5f, +0.5f, -0.5f}, {-1.0f, 0.0f, 0.0f}, {1.0f, 1.0f}},
			{{-0.5f, +0.5f, +0.5f}, {-1.0f, 0.0f, 0.0f}, {0.0f, 1.0f}},

			{{-0.5f, -0.5f, +0.5f}, {0.0f, -1.0f, 0.0f}, {0.0f, 0.0f}},
			{{+0.5f, -0.5f, +0.5f}, {0.0f, -1.0f, 0.0f}, {1.0f, 0.0f}},
			{{+0.5f, -0.5f, -0.5f}, {0.0f, -1.0f, 0.0f}, {1.0f, 1.0f}},
			{{-0.5f, -0.5f, -0.5f}, {0.0f, -1.0f, 0.0f}, {0.0f, 1.0f}},

			{{-0.5f, +0.5f, -0.5f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f}},
			{{+0.5f, +0.5f, -0.5f}, {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f}},
			{{+0.5f, +0.5f, +0.5f}, {0.0f, 1.0f, 0.0f}, {1.0f, 1.0f}},
			{{-0.5f, +0.5f, +0.5f}, {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f}},
		};

		std::vector<uint32_t> indices = {
			0, 1, 2, 2, 3, 0,
			4, 5, 6, 6, 7, 4,
			8, 9, 10, 10, 11, 8,
			12, 13, 14, 14, 15, 12,
			16, 17, 18, 18, 19, 16,
			20, 21, 22, 22, 23, 20,
		};

		cube_mesh.vertex_buffer = new veekay::graphics::Buffer(
			vertices.size() * sizeof(Vertex), vertices.data(),
			VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);

		cube_mesh.index_buffer = new veekay::graphics::Buffer(
			indices.size() * sizeof(uint32_t), indices.data(),
			VK_BUFFER_USAGE_INDEX_BUFFER_BIT);

		cube_mesh.indices = uint32_t(indices.size());
	}

	// NOTE: Add models to scene
	models.emplace_back(Model{
		plane_mesh,
		Transform{},
		Material{
			veekay::vec3{1.0f, 1.0f, 1.0f},
			veekay::vec3{0.1f, 0.1f, 0.1f},
			8.0f
		}
	});

	models.emplace_back(Model{
		cube_mesh,
		Transform{
			{-2.0f, -0.5f, -1.5f},
			{1.0f, 1.0f, 1.0f},
			{}
		},
		Material{
			veekay::vec3{1.0f, 0.1f, 0.1f},
			veekay::vec3{1.0f, 0.4f, 0.4f},
			64.0f
		}
	});

	models.emplace_back(Model{
		cube_mesh,
		Transform{
			{1.5f, -0.5f, -0.5f},
			{1.0f, 1.0f, 1.0f},
			{}
		},
		Material{
			veekay::vec3{0.1f, 1.0f, 0.1f},
			veekay::vec3{0.5f, 1.0f, 0.5f},
			48.0f
		}
	});

	models.emplace_back(Model{
		cube_mesh,
		Transform{
			{0.0f, -0.5f, 1.0f},
			{1.0f, 1.0f, 1.0f},
			{}
		},
		Material{
			veekay::vec3{0.1f, 0.1f, 1.0f},
			veekay::vec3{0.5f, 0.5f, 1.0f},
			96.0f
		}
	});

	point_lights.clear();
	point_lights.emplace_back(PointLight{
		{-2.0f, 1.5f, -2.0f},
		16.0f,
		{1.0f, 0.7f, 0.4f},
		6.0f,
		true
	});
	point_lights.emplace_back(PointLight{
		{2.0f, 1.0f, 1.5f},
		14.0f,
		{0.6f, 0.8f, 1.0f},
		7.5f,
		true
	});

	spot_lights.clear();
	spot_lights.emplace_back(SpotLight{
		{0.0f, 2.0f, 0.0f},
		18.0f,
		{0.0f, -1.0f, 0.0f},
		toRadians(18.0f),
		{0.9f, 0.9f, 1.0f},
		toRadians(26.0f),
		10.0f,
		true
	});
}

// NOTE: Destroy resources here, do not cause leaks in your program!
void shutdown() {
	VkDevice& device = veekay::app.vk_device;

	vkDestroySampler(device, missing_texture_sampler, nullptr);
	delete missing_texture;

	delete cube_mesh.index_buffer;
	delete cube_mesh.vertex_buffer;

	delete plane_mesh.index_buffer;
	delete plane_mesh.vertex_buffer;

	delete spot_lights_buffer;
	delete point_lights_buffer;
	delete model_uniforms_buffer;
	delete scene_uniforms_buffer;

	vkDestroyDescriptorSetLayout(device, descriptor_set_layout, nullptr);
	vkDestroyDescriptorPool(device, descriptor_pool, nullptr);

	vkDestroyPipeline(device, pipeline, nullptr);
	vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
	vkDestroyShaderModule(device, fragment_shader_module, nullptr);
	vkDestroyShaderModule(device, vertex_shader_module, nullptr);
}

void update(double time) {
	static double last_time = time;
	float delta_time = float(time - last_time);
	last_time = time;
	if (delta_time < 0.0f)
		delta_time = 0.0f;

	ImGuiIO& io = ImGui::GetIO();

	ImGui::Begin("Камера");
	ImGui::Text("Позиция: (%.2f, %.2f, %.2f)", camera.position.x, camera.position.y, camera.position.z);
	ImGui::Text("Повороты (рад): тангаж %.2f, рыскание %.2f", camera.rotation.x, camera.rotation.y);

	float fov = camera.fov;
	if (ImGui::SliderFloat("FOV", &fov, 30.0f, 100.0f))
		camera.fov = fov;

	float near_plane = camera.near_plane;
	float far_plane = camera.far_plane;
	if (ImGui::DragFloatRange2("Границы", &near_plane, &far_plane, 0.01f, 0.01f, 500.0f, "near %.2f", "far %.2f")) {
		camera.near_plane = std::max(0.001f, near_plane);
		camera.far_plane = std::max(camera.near_plane + 0.1f, far_plane);
	}

	int mode_index = static_cast<int>(camera.mode);
	const char* mode_labels[] = {"Look-At", "Transform"};
	if (ImGui::Combo("Режим камеры", &mode_index, mode_labels, 2)) {
		camera.setMode(static_cast<Camera::Mode>(mode_index));
	}

	if (ImGui::Button("Сохранить состояние")) {
		camera.saveSnapshot();
	}
	ImGui::SameLine();
	ImGui::BeginDisabled(!camera.has_saved_state);
	if (ImGui::Button("Восстановить")) {
		camera.restoreSnapshot();
	}
	ImGui::EndDisabled();
	ImGui::TextUnformatted("При смене режима состояние сохраняется автоматически.");
	ImGui::End();

	ImGui::Begin("Освещение");
	ImGui::TextUnformatted("Рассеянный свет");
	ImGui::ColorEdit3("Цвет##ambient", ambient_light.color.elements);
	ImGui::SliderFloat("Интенсивность##ambient", &ambient_light.intensity, 0.0f, 2.0f);

	ImGui::Separator();
	ImGui::TextUnformatted("Направленный свет");
	ImGui::ColorEdit3("Цвет##directional", directional_light.color.elements);
	ImGui::SliderFloat("Интенсивность##directional", &directional_light.intensity, 0.0f, 5.0f);
	ImGui::SliderFloat3("Направление##directional", directional_light.direction.elements, -1.0f, 1.0f);
	directional_light.direction = normalizedOrDefault(directional_light.direction, {0.0f, -1.0f, 0.0f});

	if (ImGui::CollapsingHeader("Точечные источники", ImGuiTreeNodeFlags_DefaultOpen)) {
		bool removed = false;
		for (size_t i = 0; i < point_lights.size(); ++i) {
			PointLight& light = point_lights[i];
			ImGui::PushID(static_cast<int>(i));
			ImGui::Text("Источник %zu", i + 1);
			ImGui::Checkbox("Активен", &light.enabled);
			ImGui::DragFloat3("Позиция", light.position.elements, 0.05f);
			ImGui::ColorEdit3("Цвет", light.color.elements);
			ImGui::SliderFloat("Интенсивность", &light.intensity, 0.0f, 64.0f);
			ImGui::SliderFloat("Радиус", &light.radius, 0.1f, 30.0f);
			if (ImGui::Button("Удалить")) {
				point_lights.erase(point_lights.begin() + static_cast<std::ptrdiff_t>(i));
				removed = true;
			}
			ImGui::Separator();
			ImGui::PopID();
			if (removed)
				break;
		}
		ImGui::BeginDisabled(point_lights.size() >= max_point_lights);
		if (ImGui::Button("Добавить точечный")) {
			point_lights.emplace_back(PointLight{
				camera.position,
				12.0f,
				{1.0f, 1.0f, 1.0f},
				5.0f,
				true
			});
		}
		ImGui::EndDisabled();
	}

	if (ImGui::CollapsingHeader("Прожекторы", ImGuiTreeNodeFlags_DefaultOpen)) {
		bool removed = false;
		for (size_t i = 0; i < spot_lights.size(); ++i) {
			SpotLight& light = spot_lights[i];
			ImGui::PushID(static_cast<int>(i + max_point_lights));
			ImGui::Text("Прожектор %zu", i + 1);
			ImGui::Checkbox("Активен##spot", &light.enabled);
			ImGui::DragFloat3("Позиция##spot", light.position.elements, 0.05f);
			ImGui::DragFloat3("Направление##spot", light.direction.elements, 0.01f, -1.0f, 1.0f);
			light.direction = normalizedOrDefault(light.direction, {0.0f, -1.0f, 0.0f});
			ImGui::ColorEdit3("Цвет##spot", light.color.elements);
			ImGui::SliderFloat("Интенсивность##spot", &light.intensity, 0.0f, 64.0f);
			ImGui::SliderFloat("Дальность##spot", &light.radius, 0.1f, 40.0f);

			float inner_deg = light.inner_angle * 180.0f / float(M_PI);
			float outer_deg = light.outer_angle * 180.0f / float(M_PI);
			if (ImGui::SliderFloat("Внутренний угол", &inner_deg, 1.0f, 80.0f)) {
				light.inner_angle = toRadians(inner_deg);
			}
			if (ImGui::SliderFloat("Внешний угол", &outer_deg, 1.0f, 90.0f)) {
				light.outer_angle = toRadians(outer_deg);
			}

			const float min_gap = toRadians(1.0f);
			if (light.outer_angle <= light.inner_angle + min_gap) {
				light.outer_angle = light.inner_angle + min_gap;
			}
			light.outer_angle = std::min(light.outer_angle, toRadians(89.0f));

			if (ImGui::Button("Удалить##spot")) {
				spot_lights.erase(spot_lights.begin() + static_cast<std::ptrdiff_t>(i));
				removed = true;
			}
			ImGui::Separator();
			ImGui::PopID();
			if (removed)
				break;
		}
		ImGui::BeginDisabled(spot_lights.size() >= max_spot_lights);
		if (ImGui::Button("Добавить прожектор")) {
			spot_lights.emplace_back(SpotLight{
				camera.position,
				15.0f,
				camera.forward(),
				toRadians(18.0f),
				{1.0f, 0.9f, 0.7f},
				toRadians(28.0f),
				8.0f,
				true
			});
		}
		ImGui::EndDisabled();
	}
	ImGui::End();

	ImGui::Begin("Материалы");
	for (size_t i = 0; i < models.size(); ++i) {
		Model& model = models[i];
		ImGui::PushID(static_cast<int>(i + max_point_lights + max_spot_lights));
		ImGui::Text("Модель %zu", i + 1);
		ImGui::ColorEdit3("Альбедо", model.material.albedo_color.elements);
		ImGui::ColorEdit3("Зеркальный цвет", model.material.specular_color.elements);
		ImGui::SliderFloat("Блеск", &model.material.shininess, 1.0f, 256.0f);
		ImGui::Separator();
		ImGui::PopID();
	}
	ImGui::End();

	using namespace veekay::input;
	const bool mouse_blocked = io.WantCaptureMouse;
	const bool keyboard_blocked = io.WantCaptureKeyboard;

	const bool rotating = mouse::isButtonDown(mouse::Button::right) && !mouse_blocked;
	mouse::setCaptured(rotating);

	if (rotating) {
		const veekay::vec2 move_delta = mouse::cursorDelta();
		camera.rotation.x -= move_delta.y * camera_mouse_sensitivity;
		camera.rotation.y -= move_delta.x * camera_mouse_sensitivity;

		const float pitch_limit = toRadians(89.0f);
		camera.rotation.x = std::clamp(camera.rotation.x, -pitch_limit, pitch_limit);

		if (camera.rotation.y > float(M_PI) || camera.rotation.y < -float(M_PI)) {
			camera.rotation.y = std::fmod(camera.rotation.y, 2.0f * float(M_PI));
		}
	}

	const veekay::vec3 front = camera.forward();
	const veekay::vec3 right = normalizedOrDefault(veekay::vec3::cross(front, world_up), {1.0f, 0.0f, 0.0f});
	const veekay::vec3 up = normalizedOrDefault(veekay::vec3::cross(right, front), world_up);

	if (!keyboard_blocked) {
		float speed = camera_move_speed * std::max(delta_time, 1e-3f);
		if (keyboard::isKeyDown(keyboard::Key::left_shift))
			speed *= 2.5f;

		if (keyboard::isKeyDown(keyboard::Key::left_control))
			speed *= 0.5f;

		if (keyboard::isKeyDown(keyboard::Key::w))
			camera.position += front * speed;

		if (keyboard::isKeyDown(keyboard::Key::s))
			camera.position -= front * speed;

		if (keyboard::isKeyDown(keyboard::Key::d))
			camera.position += right * speed;

		if (keyboard::isKeyDown(keyboard::Key::a))
			camera.position -= right * speed;

		if (keyboard::isKeyDown(keyboard::Key::q) || keyboard::isKeyDown(keyboard::Key::space))
			camera.position += up * speed;

		if (keyboard::isKeyDown(keyboard::Key::z))
			camera.position -= up * speed;
	}

	float aspect_ratio = float(veekay::app.window_width) / float(veekay::app.window_height);

	const veekay::mat4 view_matrix = camera.view();
	SceneUniforms scene_uniforms{};
	scene_uniforms.view_projection = camera.view_projection(aspect_ratio);
	scene_uniforms.view = view_matrix;
	scene_uniforms.camera_position = veekay::vec4{
		camera.position.x,
		camera.position.y,
		camera.position.z,
		1.0f
	};
	scene_uniforms.ambient_color = veekay::vec4{
		ambient_light.color.x,
		ambient_light.color.y,
		ambient_light.color.z,
		ambient_light.intensity
	};

	const veekay::vec3 light_dir = normalizedOrDefault(directional_light.direction, {0.0f, -1.0f, 0.0f});
	scene_uniforms.directional_direction_intensity = veekay::vec4{
		light_dir.x,
		light_dir.y,
		light_dir.z,
		directional_light.intensity
	};
	scene_uniforms.directional_color = veekay::vec4{
		directional_light.color.x,
		directional_light.color.y,
		directional_light.color.z,
		0.0f
	};

	std::array<GpuPointLight, max_point_lights> point_gpu{};
	uint32_t active_point = 0;
	for (const PointLight& light : point_lights) {
		if (!light.enabled || active_point >= max_point_lights)
			continue;

		GpuPointLight& data = point_gpu[active_point++];
		data.position_intensity = veekay::vec4{
			light.position.x,
			light.position.y,
			light.position.z,
			light.intensity
		};
		data.color_radius = veekay::vec4{
			light.color.x,
			light.color.y,
			light.color.z,
			std::max(light.radius, 0.1f)
		};
	}

	std::array<GpuSpotLight, max_spot_lights> spot_gpu{};
	uint32_t active_spot = 0;
	for (const SpotLight& light : spot_lights) {
		if (!light.enabled || active_spot >= max_spot_lights)
			continue;

		const veekay::vec3 direction = normalizedOrDefault(light.direction, {0.0f, -1.0f, 0.0f});
		const float radius = std::max(light.radius, 0.1f);

		GpuSpotLight& data = spot_gpu[active_spot++];
		data.position_radius = veekay::vec4{
			light.position.x,
			light.position.y,
			light.position.z,
			radius
		};
		data.direction_cos = veekay::vec4{
			direction.x,
			direction.y,
			direction.z,
			std::cos(light.inner_angle)
		};
		data.color_falloff = veekay::vec4{
			light.color.x * light.intensity,
			light.color.y * light.intensity,
			light.color.z * light.intensity,
			std::cos(light.outer_angle)
		};
	}

	scene_uniforms.light_counts = veekay::vec4{
		float(active_point),
		float(active_spot),
		0.0f,
		0.0f
	};

	std::vector<ModelUniforms> model_uniforms(models.size());
	for (size_t i = 0, n = models.size(); i < n; ++i) {
		const Model& model = models[i];
		ModelUniforms& uniforms = model_uniforms[i];

		uniforms.model = model.transform.matrix();
		uniforms.albedo_color = veekay::vec4{
			model.material.albedo_color.x,
			model.material.albedo_color.y,
			model.material.albedo_color.z,
			1.0f
		};
		uniforms.specular_color = veekay::vec4{
			model.material.specular_color.x,
			model.material.specular_color.y,
			model.material.specular_color.z,
			1.0f
		};
		uniforms.material_params = veekay::vec4{
			model.material.shininess,
			0.0f,
			0.0f,
			0.0f
		};
	}

	std::memcpy(scene_uniforms_buffer->mapped_region, &scene_uniforms, sizeof(SceneUniforms));
	std::memcpy(point_lights_buffer->mapped_region, point_gpu.data(), point_gpu.size() * sizeof(GpuPointLight));
	std::memcpy(spot_lights_buffer->mapped_region, spot_gpu.data(), spot_gpu.size() * sizeof(GpuSpotLight));

	const size_t alignment =
		veekay::graphics::Buffer::structureAlignment(sizeof(ModelUniforms));

	for (size_t i = 0, n = model_uniforms.size(); i < n; ++i) {
		const ModelUniforms& uniforms = model_uniforms[i];

		char* const pointer = static_cast<char*>(model_uniforms_buffer->mapped_region) + i * alignment;
		*reinterpret_cast<ModelUniforms*>(pointer) = uniforms;
	}
}

void render(VkCommandBuffer cmd, VkFramebuffer framebuffer) {
	vkResetCommandBuffer(cmd, 0);

	{ // NOTE: Start recording rendering commands
		VkCommandBufferBeginInfo info{
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
			.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
		};

		vkBeginCommandBuffer(cmd, &info);
	}

	{ // NOTE: Use current swapchain framebuffer and clear it
		VkClearValue clear_color{.color = {{0.1f, 0.1f, 0.1f, 1.0f}}};
		VkClearValue clear_depth{.depthStencil = {1.0f, 0}};

		VkClearValue clear_values[] = {clear_color, clear_depth};

		VkRenderPassBeginInfo info{
			.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
			.renderPass = veekay::app.vk_render_pass,
			.framebuffer = framebuffer,
			.renderArea = {
				.extent = {
					veekay::app.window_width,
					veekay::app.window_height
				},
			},
			.clearValueCount = 2,
			.pClearValues = clear_values,
		};

		vkCmdBeginRenderPass(cmd, &info, VK_SUBPASS_CONTENTS_INLINE);
	}

	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
	VkDeviceSize zero_offset = 0;

	VkBuffer current_vertex_buffer = VK_NULL_HANDLE;
	VkBuffer current_index_buffer = VK_NULL_HANDLE;

	const size_t model_uniorms_alignment =
		veekay::graphics::Buffer::structureAlignment(sizeof(ModelUniforms));

	for (size_t i = 0, n = models.size(); i < n; ++i) {
		const Model& model = models[i];
		const Mesh& mesh = model.mesh;

		if (current_vertex_buffer != mesh.vertex_buffer->buffer) {
			current_vertex_buffer = mesh.vertex_buffer->buffer;
			vkCmdBindVertexBuffers(cmd, 0, 1, &current_vertex_buffer, &zero_offset);
		}

		if (current_index_buffer != mesh.index_buffer->buffer) {
			current_index_buffer = mesh.index_buffer->buffer;
			vkCmdBindIndexBuffer(cmd, current_index_buffer, zero_offset, VK_INDEX_TYPE_UINT32);
		}

		uint32_t offset = i * model_uniorms_alignment;
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
		                    0, 1, &descriptor_set, 1, &offset);

		vkCmdDrawIndexed(cmd, mesh.indices, 1, 0, 0, 0);
	}

	vkCmdEndRenderPass(cmd);
	vkEndCommandBuffer(cmd);
}

} // namespace

int main() {
	return veekay::run({
		.init = initialize,
		.shutdown = shutdown,
		.update = update,
		.render = render,
	});
}
