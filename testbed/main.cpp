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
#include <exception>
#include <utility>

#include <veekay/veekay.hpp>

#include <vulkan/vulkan_core.h>
#include <imgui.h>
#include <lodepng.h>

namespace {

constexpr uint32_t max_models = 1024;
constexpr uint32_t max_material_textures = 64;
constexpr float camera_mouse_sensitivity = 0.0025f;
constexpr float camera_move_speed = 3.0f;
constexpr veekay::vec3 world_up{0.0f, 1.0f, 0.0f};

float toRadians(float degrees);

// ОБНОВЛЕННАЯ СТРУКТУРА: Материал с тремя текстурами
struct Material {
	VkDescriptorSet texture_descriptor_set;
	veekay::graphics::Texture* albedo_texture;
	veekay::graphics::Texture* specular_texture;
	veekay::graphics::Texture* emissive_texture;
	VkSampler sampler;
};

struct Vertex {
	veekay::vec3 position;
	veekay::vec3 normal;
	veekay::vec2 uv;
	// NOTE: You can add more attributes
};

struct SceneUniforms {
	veekay::mat4 view_projection;
	veekay::vec3 ambient_light; float _pad0;
	veekay::vec3 directional_light_direction; float _pad1;
	veekay::vec3 directional_light_color;
	float directional_light_enabled;
	veekay::vec3 camera_position;
	float _pad2;
	float ambient_light_enabled;
	float _pad3;
};

struct ModelUniforms {
	veekay::mat4 model;
	veekay::vec3 albedo_color; float _pad0;
	veekay::vec3 specular_color; float _pad1;
	float shininess; float _pad2[3];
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
	veekay::vec3 albedo_color;
	veekay::vec3 specular_color;
	float shininess;
	Material* material;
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

struct CameraState {
	veekay::vec3 position;
	veekay::vec3 rotation;
};

struct Camera {
	constexpr static float default_fov = 60.0f;
	constexpr static float default_near_plane = 0.01f;
	constexpr static float default_far_plane = 100.0f;

	veekay::vec3 position = {};
	veekay::vec3 rotation = {};
	veekay::vec3 target = {0.0f, 0.0f, 0.0f};
	veekay::vec3 up = {0.0f, 1.0f, 0.0f};
	veekay::vec3 saved_position = {};
	veekay::vec3 saved_rotation = {};

	float fov = default_fov;
	float near_plane = default_near_plane;
	float far_plane = default_far_plane;

	veekay::mat4 view() const;
	veekay::mat4 view_projection(float aspect_ratio) const;

	void save_state() {
		saved_position = position;
		saved_rotation = rotation;
	}

	void restore_state() {
		position = saved_position;
		rotation = saved_rotation;
	}
};

inline namespace {
	Camera camera{
		.position = {0.0f, -0.5f, -3.0f}
	};

	std::vector<Model> models;
	AmbientLight ambient_light{};
	DirectionalLight directional_light{};
}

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

	Mesh plane_mesh;
	Mesh cube_mesh;

	veekay::graphics::Texture* missing_texture;
	VkSampler missing_texture_sampler;

	// Текстуры для разных каналов
	veekay::graphics::Texture* ground_albedo = nullptr;
	veekay::graphics::Texture* brick_albedo = nullptr;
	veekay::graphics::Texture* wood_albedo = nullptr;
	veekay::graphics::Texture* metal_albedo = nullptr;

	// Specular текстуры
	veekay::graphics::Texture* ground_specular = nullptr;
	veekay::graphics::Texture* brick_specular = nullptr;
	veekay::graphics::Texture* wood_specular = nullptr;
	veekay::graphics::Texture* metal_specular = nullptr;

	// Emissive текстуры
	veekay::graphics::Texture* ground_emissive = nullptr;
	veekay::graphics::Texture* brick_emissive = nullptr;
	veekay::graphics::Texture* wood_emissive = nullptr;
	veekay::graphics::Texture* metal_emissive = nullptr;

	// Дополнительные текстуры
	veekay::graphics::Texture* aphex_logo_texture = nullptr;

	// Материалы
	std::vector<Material> materials;
	VkDescriptorSetLayout material_descriptor_set_layout;
	VkDescriptorPool material_descriptor_pool;
	VkSampler common_sampler;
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
	float yaw = rotation.y;
	float pitch = rotation.x;

	veekay::vec3 front = {
		cos(yaw) * cos(pitch),
		sin(pitch),
		sin(yaw) * cos(pitch)
	};

	front = veekay::vec3::normalized(front);
	veekay::vec3 world_up = {0.0f, 1.0f, 0.0f};
	veekay::vec3 right = veekay::vec3::normalized(veekay::vec3::cross(front, world_up));
	veekay::vec3 up = veekay::vec3::cross(right, front);

	veekay::mat4 view_matrix = veekay::mat4::identity();
	view_matrix[0] = veekay::vec4({right.x, up.x, -front.x, 0.0f});
	view_matrix[1] = veekay::vec4({right.y, up.y, -front.y, 0.0f});
	view_matrix[2] = veekay::vec4({right.z, up.z, -front.z, 0.0f});
	view_matrix[3] = veekay::vec4({
		-veekay::vec3::dot(right, position),
		-veekay::vec3::dot(up, position),
		veekay::vec3::dot(front, position),
		1.0f
	});

	return view_matrix;
}

veekay::mat4 Camera::view_projection(float aspect_ratio) const {
	auto projection = veekay::mat4::projection(fov, aspect_ratio, near_plane, far_plane);
	return view() * projection;
}

uint8_t floatToByte(float value) {
	value = std::clamp(value, 0.0f, 1.0f);
	return static_cast<uint8_t>(value * 255.0f + 0.5f);
}

float mixChannel(float a, float b, float factor) {
	return a * (1.0f - factor) + b * factor;
}

// ПУНКТ 1: Функция загрузки текстуры из файла
// ПУНКТ 2: Создание текстур через veekay::graphics::Texture
veekay::graphics::Texture* loadTextureFromFile(VkCommandBuffer cmd, const char* filename) {
	std::vector<unsigned char> image;
	unsigned width, height;

	unsigned error = lodepng::decode(image, width, height, filename);
	if (error) {
		// Пробуем альтернативный путь, если первый не сработал
		std::string alt_path = "./assets/";
		if (strstr(filename, "assets/") == nullptr) {
			// Извлекаем только имя файла из пути
			const char* basename = strrchr(filename, '/');
			if (basename) {
				alt_path += (basename + 1);
			} else {
				basename = strrchr(filename, '\\');
				if (basename) {
					alt_path += (basename + 1);
				} else {
					alt_path += filename;
				}
			}
		} else {
			alt_path = filename;
		}
		error = lodepng::decode(image, width, height, alt_path.c_str());
		if (error) {
			std::cerr << "Failed to load texture '" << filename << "' and '" << alt_path << "': " << lodepng_error_text(error) << std::endl;
			return nullptr;
		}
		std::cout << "Loaded texture from alternative path: " << alt_path << std::endl;
	}

	std::cout << "Loaded texture: " << filename << " (" << width << "x" << height << ")" << std::endl;

	try {
		// Конвертируем RGBA в BGRA для совместимости
		std::vector<uint32_t> bgra_pixels(width * height);
		for (size_t i = 0; i < width * height; i++) {
			uint32_t r = image[i * 4 + 0];
			uint32_t g = image[i * 4 + 1];
			uint32_t b = image[i * 4 + 2];
			uint32_t a = image[i * 4 + 3];
			bgra_pixels[i] = (a << 24) | (r << 16) | (g << 8) | b;
		}
		return new veekay::graphics::Texture(cmd, width, height,
			VK_FORMAT_B8G8R8A8_UNORM,
			bgra_pixels.data());
	} catch (const std::exception& e) {
		std::cerr << "Failed to create texture from '" << filename << "': " << e.what() << std::endl;
		return nullptr;
	}
}

// НОВАЯ ФУНКЦИЯ: Создание простой текстуры программно
veekay::graphics::Texture* createSolidColorTexture(VkCommandBuffer cmd, uint32_t color, int width = 2, int height = 2) {
	std::vector<uint32_t> pixels(width * height, color);
	return new veekay::graphics::Texture(cmd, width, height, VK_FORMAT_B8G8R8A8_UNORM, pixels.data());
}

// ПУНКТ 3: Создание сэмплера с разумными параметрами
VkSampler createTextureSampler() {
	VkSamplerCreateInfo sampler_info{
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,
		.minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.mipLodBias = 0.0f,
		.anisotropyEnable = VK_FALSE,
		.maxAnisotropy = 1.0f,
		.compareEnable = VK_FALSE,
		.compareOp = VK_COMPARE_OP_ALWAYS,
		.minLod = 0.0f,
		.maxLod = 12.0f,
		.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK,
		.unnormalizedCoordinates = VK_FALSE,
	};
	VkSampler sampler;
	if (vkCreateSampler(veekay::app.vk_device, &sampler_info, nullptr, &sampler) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan texture sampler\n";
		return VK_NULL_HANDLE;
	}
	return sampler;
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

		// ОБНОВЛЕННЫЙ ПУЛ: больше дескрипторов для трех текстур на материал
		{
			VkDescriptorPoolSize material_pool_size = {
				.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
				.descriptorCount = 10 * 3, // 10 материалов × 3 текстуры
			};
			VkDescriptorPoolCreateInfo material_pool_info = {
				.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
				.maxSets = 10,
				.poolSizeCount = 1,
				.pPoolSizes = &material_pool_size,
			};
			if (vkCreateDescriptorPool(device, &material_pool_info, nullptr,
								   &material_descriptor_pool) != VK_SUCCESS) {
				std::cerr << "Failed to create material descriptor pool\n";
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
			VkDescriptorSetLayoutBinding bindings[3] = {
				{
					.binding = 0,
					.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
					.descriptorCount = 1,
					.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
				},
				{
					.binding = 1,
					.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
					.descriptorCount = 1,
					.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
				},
				{
					.binding = 2,
					.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
					.descriptorCount = 1,
					.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
				},
			};

			VkDescriptorSetLayoutCreateInfo info{
				.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
				.bindingCount = 3,
				.pBindings = bindings,
			};

			if (vkCreateDescriptorSetLayout(device, &info, nullptr,
			                                &material_descriptor_set_layout) != VK_SUCCESS) {
				std::cerr << "Failed to create material descriptor set layout\n";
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

		VkDescriptorSetLayout layouts[] = {
			descriptor_set_layout,
			material_descriptor_set_layout
		};

		// NOTE: Declare external data sources, only push constants this time
		VkPipelineLayoutCreateInfo layout_info{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			.setLayoutCount = 2,
			.pSetLayouts = layouts,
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

	// Создание fallback текстуры
	{
		VkSamplerCreateInfo info{
			.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
			.magFilter = VK_FILTER_NEAREST,
			.minFilter = VK_FILTER_NEAREST,
			.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
			.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
			.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
			.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
			.mipLodBias = 0.0f,
			.anisotropyEnable = VK_FALSE,
			.maxAnisotropy = 1.0f,
			.compareEnable = VK_FALSE,
			.compareOp = VK_COMPARE_OP_ALWAYS,
			.minLod = 0.0f,
			.maxLod = 0.0f,
			.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK,
			.unnormalizedCoordinates = VK_FALSE,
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
		missing_texture = new veekay::graphics::Texture(cmd, 2, 2, VK_FORMAT_B8G8R8A8_UNORM, pixels);
	}

	// ПУНКТ 3: Создание общего сэмплера
	common_sampler = createTextureSampler();
	if (!common_sampler) {
		std::cerr << "Failed to create common texture sampler\n";
		veekay::app.running = false;
		return;
	}

	// Загрузка albedo текстур
	ground_albedo = loadTextureFromFile(cmd, "./assets/aphex.png");
	brick_albedo = loadTextureFromFile(cmd, "./assets/aphex.png");
	wood_albedo = loadTextureFromFile(cmd, "./assets/aphex.png");
	metal_albedo = loadTextureFromFile(cmd, "./assets/aphex.png");

	// Загрузка specular текстур (можно использовать реальные или создать искусственные)
	ground_specular = loadTextureFromFile(cmd, "./assets/lenna.png");
	if (!ground_specular) {
		ground_specular = createSolidColorTexture(cmd, 0xFF202020); // Темно-серая
	}

	brick_specular = loadTextureFromFile(cmd, "./assets/lenna.png");
	if (!brick_specular) {
		brick_specular = createSolidColorTexture(cmd, 0xFF404040); // Средне-серая
	}

	wood_specular = loadTextureFromFile(cmd, "./assets/lenna.png");
	if (!wood_specular) {
		wood_specular = createSolidColorTexture(cmd, 0xFF606060); // Светло-серая
	}

	metal_specular = createSolidColorTexture(cmd, 0xFFFFFFFF); // Яркая

	// Загрузка emissive текстур
	ground_emissive = loadTextureFromFile(cmd, "./assets/lenna.png");
	if (!ground_emissive) {
		ground_emissive = createSolidColorTexture(cmd, 0xFF000000); // Черная
	}

	// Загрузка aphex-twin-logo-png-transparent.png
	aphex_logo_texture = loadTextureFromFile(cmd, "./assets/aphex.png");
	if (!aphex_logo_texture) {
		std::cerr << "Warning: aphex_logo_texture failed to load, using missing_texture\n";
		aphex_logo_texture = missing_texture; // Fallback если не загрузилась
	} else {
		std::cout << "Successfully loaded aphex_logo_texture\n";
	}

	brick_emissive = createSolidColorTexture(cmd, 0xFFFF0000); // Красная
	wood_emissive = createSolidColorTexture(cmd, 0xFF000000); // Черная
	metal_emissive = createSolidColorTexture(cmd, 0xFF101020); // Темно-синяя

	// Fallback если основные текстуры не загрузились
	if (!ground_albedo) ground_albedo = missing_texture;
	if (!brick_albedo) brick_albedo = missing_texture;
	if (!wood_albedo) wood_albedo = missing_texture;
	if (!metal_albedo) metal_albedo = missing_texture;
	if (!ground_specular) ground_specular = missing_texture;
	if (!brick_specular) brick_specular = missing_texture;
	if (!wood_specular) wood_specular = missing_texture;
	if (!ground_emissive) ground_emissive = missing_texture;
	if (!brick_emissive) brick_emissive = missing_texture;
	if (!wood_emissive) wood_emissive = missing_texture;
	if (!metal_emissive) metal_emissive = missing_texture;

	// СОЗДАНИЕ МАТЕРИАЛОВ С ТРЕМЯ ТЕКСТУРАМИ
	std::vector<veekay::graphics::Texture*> albedo_textures = {ground_albedo, brick_albedo, wood_albedo, metal_albedo};
	std::vector<veekay::graphics::Texture*> specular_textures = {ground_specular, brick_specular, wood_specular, metal_specular};
	std::vector<veekay::graphics::Texture*> emissive_textures = {ground_emissive, brick_emissive, wood_emissive, metal_emissive};

	// ПУНКТ 4: Записать в набор дескрипторов новую привязку (дескриптор – изображение+сэмплер)
	// ПУНКТ 7: Система материалов с разными наборами дескрипторов, привязываемых в рендеринге.
	for (size_t i = 0; i < albedo_textures.size(); i++) {
		VkDescriptorSetAllocateInfo alloc_info = {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
			.descriptorPool = material_descriptor_pool,
			.descriptorSetCount = 1,
			.pSetLayouts = &material_descriptor_set_layout,
		};
		VkDescriptorSet descriptor_set;
		if (vkAllocateDescriptorSets(device, &alloc_info, &descriptor_set) != VK_SUCCESS) {
			std::cerr << "Failed to allocate material descriptor set\n";
			continue;
		}

		VkDescriptorImageInfo albedo_image_info = {
			.sampler = common_sampler,
			.imageView = albedo_textures[i]->view,
			.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		};

		VkDescriptorImageInfo specular_image_info = {
			.sampler = common_sampler,
			.imageView = specular_textures[i]->view,
			.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		};

		VkDescriptorImageInfo emissive_image_info = {
			.sampler = common_sampler,
			.imageView = emissive_textures[i]->view,
			.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		};

		VkWriteDescriptorSet writes[3] = {
			{
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = descriptor_set,
				.dstBinding = 0,
				.dstArrayElement = 0,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
				.pImageInfo = &albedo_image_info,
			},
			{
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = descriptor_set,
				.dstBinding = 1,
				.dstArrayElement = 0,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
				.pImageInfo = &specular_image_info,
			},
			{
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = descriptor_set,
				.dstBinding = 2,
				.dstArrayElement = 0,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
				.pImageInfo = &emissive_image_info,
			}
		};

		vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);

		materials.push_back(Material{
			.texture_descriptor_set = descriptor_set,
			.albedo_texture = albedo_textures[i],
			.specular_texture = specular_textures[i],
			.emissive_texture = emissive_textures[i],
			.sampler = common_sampler
		});
	}

	// Создание материала с aphex_logo_texture
	{
		if (!aphex_logo_texture) {
			std::cerr << "Error: aphex_logo_texture is null, cannot create material\n";
		} else {
			VkDescriptorSetAllocateInfo alloc_info = {
				.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
				.descriptorPool = material_descriptor_pool,
				.descriptorSetCount = 1,
				.pSetLayouts = &material_descriptor_set_layout,
			};
			VkDescriptorSet descriptor_set;
			if (vkAllocateDescriptorSets(device, &alloc_info, &descriptor_set) == VK_SUCCESS) {
			VkDescriptorImageInfo albedo_image_info = {
				.sampler = common_sampler,
				.imageView = aphex_logo_texture->view,
				.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			};

			VkDescriptorImageInfo specular_image_info = {
				.sampler = common_sampler,
				.imageView = metal_specular->view,
				.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			};

			VkDescriptorImageInfo emissive_image_info = {
				.sampler = common_sampler,
				.imageView = metal_emissive->view,
				.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			};

			VkWriteDescriptorSet writes[3] = {
				{
					.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
					.dstSet = descriptor_set,
					.dstBinding = 0,
					.dstArrayElement = 0,
					.descriptorCount = 1,
					.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
					.pImageInfo = &albedo_image_info,
				},
				{
					.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
					.dstSet = descriptor_set,
					.dstBinding = 1,
					.dstArrayElement = 0,
					.descriptorCount = 1,
					.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
					.pImageInfo = &specular_image_info,
				},
				{
					.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
					.dstSet = descriptor_set,
					.dstBinding = 2,
					.dstArrayElement = 0,
					.descriptorCount = 1,
					.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
					.pImageInfo = &emissive_image_info,
				}
			};

			vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);

				materials.push_back(Material{
					.texture_descriptor_set = descriptor_set,
					.albedo_texture = aphex_logo_texture,
					.specular_texture = metal_specular,
					.emissive_texture = metal_emissive,
					.sampler = common_sampler
				});
				std::cout << "Successfully created aphex logo material (index " << (materials.size() - 1) << ")\n";
			} else {
				std::cerr << "Error: Failed to allocate descriptor set for aphex logo material\n";
			}
		}
	}

	{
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

	// ПУНКТ 7: Создание моделей с разными материалами
	models.emplace_back(Model{
		.mesh = plane_mesh,
		.transform = Transform{},
		.albedo_color = veekay::vec3{1.0f, 1.0f, 1.0f},
		.specular_color = veekay::vec3{1.0f, 1.0f, 1.0f},
		.shininess = 32.0f,
		.material = &materials[0]  // Ground material
	});

	// Применение aphex logo материала к первому кубу
	// Используем последний созданный материал (должен быть индекс 4, если все материалы созданы)
	if (materials.size() >= 5) {
		models.emplace_back(Model{
			.mesh = cube_mesh,
			.transform = Transform{
				.position = {-2.0f, -0.5f, -1.5f},
			},
			.albedo_color = veekay::vec3{1.0f, 1.0f, 1.0f},
			.specular_color = veekay::vec3{1.0f, 0.5f, 0.3f},
			.shininess = 64.0f,
			.material = &materials[4]  // Aphex logo material
		});
		std::cout << "Applied aphex logo material to first cube (material index 4)\n";
	} else {
		std::cerr << "Warning: aphex logo material not found (materials.size()=" << materials.size() << "), using brick material instead\n";
		models.emplace_back(Model{
			.mesh = cube_mesh,
			.transform = Transform{
				.position = {-2.0f, -0.5f, -1.5f},
			},
			.albedo_color = veekay::vec3{1.0f, 1.0f, 1.0f},
			.specular_color = veekay::vec3{1.0f, 0.5f, 0.3f},
			.shininess = 64.0f,
			.material = &materials[1]  // Brick material as fallback
		});
	}

	models.emplace_back(Model{
		.mesh = cube_mesh,
		.transform = Transform{
			.position = {1.5f, -0.5f, -0.5f},
		},
		.albedo_color = veekay::vec3{1.0f, 1.0f, 1.0f},
		.specular_color = veekay::vec3{0.5f, 0.7f, 0.3f},
		.shininess = 128.0f,
		.material = &materials[2]  // Wood material
	});

	models.emplace_back(Model{
		.mesh = cube_mesh,
		.transform = Transform{
			.position = {0.0f, -0.5f, 1.0f},
		},
		.albedo_color = veekay::vec3{1.0f, 1.0f, 1.0f},
		.specular_color = veekay::vec3{0.8f, 0.8f, 1.0f},
		.shininess = 256.0f,
		.material = &materials[3]  // Metal material
	});

}

// NOTE: Destroy resources here, do not cause leaks in your program!
void shutdown() {
	VkDevice& device = veekay::app.vk_device;

	// Освобождение ресурсов материалов
	for (auto& material : materials) {
		if (material.albedo_texture != missing_texture) {
			delete material.albedo_texture;
		}
		if (material.specular_texture != missing_texture && 
		    material.specular_texture != material.albedo_texture) {
			delete material.specular_texture;
		}
		if (material.emissive_texture != missing_texture && 
		    material.emissive_texture != material.albedo_texture) {
			delete material.emissive_texture;
		}
	}
	materials.clear();

	// Освобождение дополнительных текстур
	if (aphex_logo_texture && aphex_logo_texture != missing_texture) {
		delete aphex_logo_texture;
	}

	if (common_sampler) {
		vkDestroySampler(device, common_sampler, nullptr);
	}

	vkDestroyDescriptorPool(device, material_descriptor_pool, nullptr);
	vkDestroyDescriptorSetLayout(device, material_descriptor_set_layout, nullptr);
	vkDestroySampler(device, missing_texture_sampler, nullptr);
	delete missing_texture;

	delete cube_mesh.index_buffer;
	delete cube_mesh.vertex_buffer;

	delete plane_mesh.index_buffer;
	delete plane_mesh.vertex_buffer;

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

	if (ImGui::Button("Сохранить состояние")) {
		camera.save_state();
	}
	ImGui::SameLine();
	if (ImGui::Button("Восстановить")) {
		camera.restore_state();
	}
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

	ImGui::End();

	ImGui::Begin("Материалы");
	for (size_t i = 0; i < models.size(); ++i) {
		Model& model = models[i];
		ImGui::PushID(static_cast<int>(i));
		ImGui::Text("Модель %zu", i + 1);
		ImGui::ColorEdit3("Альбедо", model.albedo_color.elements);
		ImGui::ColorEdit3("Зеркальный цвет", model.specular_color.elements);
		ImGui::SliderFloat("Блеск", &model.shininess, 1.0f, 256.0f);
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

	float yaw = camera.rotation.y;
	float pitch = camera.rotation.x;

	veekay::vec3 front = {
		cos(yaw) * cos(pitch),
		sin(pitch),
		sin(yaw) * cos(pitch)
	};

	front = veekay::vec3::normalized(front);
	veekay::vec3 world_up = {0.0f, 1.0f, 0.0f};
	veekay::vec3 right = veekay::vec3::normalized(veekay::vec3::cross(front, world_up));
	veekay::vec3 up = veekay::vec3::cross(right, front);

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

	SceneUniforms scene_uniforms{
		.view_projection = camera.view_projection(aspect_ratio),
		.ambient_light = ambient_light.color * ambient_light.intensity,
		.directional_light_direction = veekay::vec3::normalized(directional_light.direction),
		.directional_light_color = directional_light.color * directional_light.intensity,
		.directional_light_enabled = 1.0f,
		.camera_position = camera.position,
		._pad2 = 0.0f,
		.ambient_light_enabled = 1.0f,
		._pad3 = 0.0f,
	};

	std::vector<ModelUniforms> model_uniforms(models.size());
	for (size_t i = 0, n = models.size(); i < n; ++i) {
		const Model& model = models[i];
		ModelUniforms& uniforms = model_uniforms[i];

		uniforms.model = model.transform.matrix();
		uniforms.albedo_color = model.albedo_color;
		uniforms.specular_color = model.specular_color;
		uniforms.shininess = model.shininess;
	}

	*(SceneUniforms*)scene_uniforms_buffer->mapped_region = scene_uniforms;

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

		// Bind descriptor set for uniform buffers (set = 0)
		uint32_t offset = i * model_uniorms_alignment;
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
		                        0, 1, &descriptor_set, 1, &offset);

		// ПУНКТ 7: Привязка набора дескрипторов для текстур материала
		if (model.material) {
			vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
			                        1, 1, &model.material->texture_descriptor_set, 0, nullptr);
		}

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
