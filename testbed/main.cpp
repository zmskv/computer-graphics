#include <cstdint>
#include <climits>
#include <vector>
#include <iostream>
#include <fstream>
#include <cmath>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <veekay/veekay.hpp>

#include <imgui.h>
#include <vulkan/vulkan_core.h>

namespace {


// camera_fov: Угол обзора камеры в градусах 
constexpr float camera_fov = 70.0f;

// camera_near_plane: Ближайшая плоскость отсечения 
constexpr float camera_near_plane = 0.1f;

// camera_far_plane: Дальняя плоскость отсечения 
constexpr float camera_far_plane = 100.0f;


// Матрица 4x4 для трансформаций в 3D пространстве
// Используется для перемещения, вращения, масштабирования и проекции объектов
struct Matrix {
	float m[4][4]; 
};

// Вектор в 3D пространстве (X, Y, Z координаты)
// Используется для позиций, цветов (RGB), направлений
struct Vector {
	float x, y, z;
};

// Вершина пирамиды содержит:
//   - position: координаты вершины в 3D пространстве 
//   - color: цвет вершины в формате RGB 
struct Vertex {
	Vector position;  // 3D координаты вершины
	Vector color;     // RGB цвет вершины (0.0-1.0 для каждого канала)
};

// Константы, передаваемые в шейдеры через push constants
// Эти данные доступны и в vertex, и в fragment shader
struct ShaderConstants {
	Matrix projection;  // Матрица проекции 
	Matrix transform;  // Матрица трансформации объекта 
	Vector color;      // Универсальный цвет 
};

struct VulkanBuffer {
	VkBuffer buffer;
	VkDeviceMemory memory;
};

VkShaderModule vertex_shader_module;
VkShaderModule fragment_shader_module;
VkPipelineLayout pipeline_layout;
VkPipeline pipeline;

// NOTE: Declare buffers and other variables here
VulkanBuffer vertex_buffer;
VulkanBuffer index_buffer;



// Угол поворота всей системы вокруг Z-оси (в радианах)
// Используется для анимации вращения обеих пирамид
float system_rotation = 0.0f;

// Масштаб дочерней пирамиды относительно родительской
float child_scale = 0.5f;

// Радиус орбиты дочерней пирамиды вокруг родительской
float orbit_radius = 3.0f;

// Автоматическое вращение системы по времени
bool auto_rotate = true;

// Стек матриц для иерархических трансформаций
std::vector<Matrix> matrix_stack;

Matrix identity() {
	Matrix result{};

	// Диагональ матрицы заполняется единицами, остальное - нули
	result.m[0][0] = 1.0f;  // Масштаб по X
	result.m[1][1] = 1.0f;  // Масштаб по Y
	result.m[2][2] = 1.0f;  // Масштаб по Z
	result.m[3][3] = 1.0f;  // Однородная координата 
	
	return result;
}

// Создает матрицу перспективной проекции
// Преобразует 3D координаты в экранные координаты с учетом перспективы
// Параметры:
//   - fov: угол обзора в градусах
//   - aspect_ratio: соотношение сторон окна (ширина / высота)
//   - near: ближняя плоскость отсечения
//   - far: дальняя плоскость отсечения
Matrix projection(float fov, float aspect_ratio, float near, float far) {
	Matrix result{};

	// Преобразуем угол обзора из градусов в радианы
	const float radians = fov * M_PI / 180.0f;
	// Вычисляем котангенс половины угла обзора (для создания пирамиды обзора)
	const float cot = 1.0f / tanf(radians / 2.0f);

	// Масштабирование по X с учетом соотношения сторон
	result.m[0][0] = cot / aspect_ratio;
	// Масштабирование по Y 
	result.m[1][1] = cot;
	// Компонента для сохранения Z-координаты 
	result.m[2][3] = 1.0f;

	// Настройка диапазона глубины: преобразует Z из [near, far] в [0, 1]
	result.m[2][2] = far / (far - near);
	result.m[3][2] = (-near * far) / (far - near);

	return result;
}

// Создает матрицу перемещения (трансляции)
// Параметр vector задает смещение по осям X, Y, Z
// Примеры:
//   - translation({1.0, 0.0, 0.0}) - смещение на 1 единицу вправо по X
//   - translation({0.0, -2.0, 5.0}) - смещение вниз на 2, вперед на 5
Matrix translation(Vector vector) {
	Matrix result = identity();

	// Последний столбец матрицы хранит смещение
	result.m[3][0] = vector.x;  // Смещение по оси X
	result.m[3][1] = vector.y;  // Смещение по оси Y
	result.m[3][2] = vector.z;  // Смещение по оси Z

	return result;
}

// Создает матрицу вращения вокруг произвольной оси
// Параметры:
//   - axis: ось вращения (направляющий вектор, например {0,0,1} для Z-оси)
//   - angle: угол поворота в радианах 
// Примеры:
//   - rotation({0, 0, 1}, 1.57) - поворот на 90° вокруг Z-оси (вертикальной)
//   - rotation({1, 0, 0}, 0.52) - поворот на 30° вокруг X-оси (горизонтальной)
//   - rotation({0, 1, 0}, M_PI) - поворот на 180° вокруг Y-оси
Matrix rotation(Vector axis, float angle) {
	Matrix result{};

	// Нормализуем ось вращения
	// Это нужно, чтобы длина оси не влияла на результат
	float length = sqrtf(axis.x * axis.x + axis.y * axis.y + axis.z * axis.z);

	axis.x /= length;
	axis.y /= length;
	axis.z /= length;

	// Вычисляем синус и косинус угла один раз
	float sina = sinf(angle);
	float cosa = cosf(angle);
	float cosv = 1.0f - cosa; 


	// Первая строка матрицы (преобразование X координаты)
	result.m[0][0] = (axis.x * axis.x * cosv) + cosa;
	result.m[0][1] = (axis.x * axis.y * cosv) + (axis.z * sina);
	result.m[0][2] = (axis.x * axis.z * cosv) - (axis.y * sina);

	// Вторая строка матрицы (преобразование Y координаты)
	result.m[1][0] = (axis.y * axis.x * cosv) - (axis.z * sina);
	result.m[1][1] = (axis.y * axis.y * cosv) + cosa;
	result.m[1][2] = (axis.y * axis.z * cosv) + (axis.x * sina);

	// Третья строка матрицы (преобразование Z координаты)
	result.m[2][0] = (axis.z * axis.x * cosv) + (axis.y * sina);
	result.m[2][1] = (axis.z * axis.y * cosv) - (axis.x * sina);
	result.m[2][2] = (axis.z * axis.z * cosv) + cosa;

	// Однородная координата
	result.m[3][3] = 1.0f;

	return result;
}

// Умножает две матрицы: result = a * b
Matrix multiply(const Matrix& a, const Matrix& b) {
	Matrix result{};

	for (int j = 0; j < 4; j++) {      
		for (int i = 0; i < 4; i++) {    
			for (int k = 0; k < 4; k++) {  
				result.m[j][i] += a.m[j][k] * b.m[k][i];
			}
		}
	}

	return result;
}

// Создает матрицу масштабирования
// Параметр scale_vector задает масштаб по осям X, Y, Z
// Примеры:
//   - scale({2.0, 2.0, 2.0}) - увеличение в 2 раза по всем осям
//   - scale({0.5, 0.5, 0.5}) - уменьшение в 2 раза
//   - scale({1.0, 2.0, 1.0}) - растяжение только по Y (увеличение высоты)
Matrix scale(Vector scale_vector) {
	Matrix result = identity();

	// Масштабирование задается на диагонали матрицы
	result.m[0][0] = scale_vector.x;  // Масштаб по оси X
	result.m[1][1] = scale_vector.y;  // Масштаб по оси Y
	result.m[2][2] = scale_vector.z;  // Масштаб по оси Z

	return result;
}


// Добавляет матрицу в стек для иерархических трансформаций
// Используется для создания сложных систем объектов, где дочерние объекты
// наследуют трансформации родительских объектов
void pushMatrix(const Matrix& matrix) {
	matrix_stack.push_back(matrix);
}

// Удаляет последнюю матрицу из стека
// Возвращает к предыдущему уровню иерархии трансформаций
void popMatrix() {
	if (!matrix_stack.empty()) {
		matrix_stack.pop_back();
	}
}

// Возвращает текущую матрицу трансформации из стека
// Если стек пуст, возвращает единичную матрицу
Matrix getCurrentMatrix() {
	if (matrix_stack.empty()) {
		return identity();
	}
	return matrix_stack.back();
}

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

VulkanBuffer createBuffer(size_t size, void *data, VkBufferUsageFlags usage) {
	VkDevice& device = veekay::app.vk_device;
	VkPhysicalDevice& physical_device = veekay::app.vk_physical_device;
	
	VulkanBuffer result{};

	{
		// NOTE: We create a buffer of specific usage with specified size
		VkBufferCreateInfo info{
			.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
			.size = size,
			.usage = usage,
			.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		};

		if (vkCreateBuffer(device, &info, nullptr, &result.buffer) != VK_SUCCESS) {
			std::cerr << "Failed to create Vulkan buffer\n";
			return {};
		}
	}

	// NOTE: Creating a buffer does not allocate memory,
	//       only a buffer **object** was created.
	//       So, we allocate memory for the buffer

	{
		// NOTE: Ask buffer about its memory requirements
		VkMemoryRequirements requirements;
		vkGetBufferMemoryRequirements(device, result.buffer, &requirements);

		// NOTE: Ask GPU about types of memory it supports
		VkPhysicalDeviceMemoryProperties properties;
		vkGetPhysicalDeviceMemoryProperties(physical_device, &properties);

		// NOTE: We want type of memory which is visible to both CPU and GPU
		// NOTE: HOST is CPU, DEVICE is GPU; we are interested in "CPU" visible memory
		// NOTE: COHERENT means that CPU cache will be invalidated upon mapping memory region
		const VkMemoryPropertyFlags flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
		                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

		// NOTE: Linear search through types of memory until
		//       one type matches the requirements, thats the index of memory type
		uint32_t index = UINT_MAX;
		for (uint32_t i = 0; i < properties.memoryTypeCount; ++i) {
			const VkMemoryType& type = properties.memoryTypes[i];

			if ((requirements.memoryTypeBits & (1 << i)) &&
			    (type.propertyFlags & flags) == flags) {
				index = i;
				break;
			}
		}

		if (index == UINT_MAX) {
			std::cerr << "Failed to find required memory type to allocate Vulkan buffer\n";
			return {};
		}

		// NOTE: Allocate required memory amount in appropriate memory type
		VkMemoryAllocateInfo info{
			.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
			.allocationSize = requirements.size,
			.memoryTypeIndex = index,
		};

		if (vkAllocateMemory(device, &info, nullptr, &result.memory) != VK_SUCCESS) {
			std::cerr << "Failed to allocate Vulkan buffer memory\n";
			return {};
		}

		// NOTE: Link allocated memory with a buffer
		if (vkBindBufferMemory(device, result.buffer, result.memory, 0) != VK_SUCCESS) {
			std::cerr << "Failed to bind Vulkan  buffer memory\n";
			return {};
		}

		// NOTE: Get pointer to allocated memory
		void* device_data;
		vkMapMemory(device, result.memory, 0, requirements.size, 0, &device_data);

		memcpy(device_data, data, size);

		vkUnmapMemory(device, result.memory);
	}

	return result;
}

void destroyBuffer(const VulkanBuffer& buffer) {
	VkDevice& device = veekay::app.vk_device;

	vkFreeMemory(device, buffer.memory, nullptr);
	vkDestroyBuffer(device, buffer.buffer, nullptr);
}

void initialize() {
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
				.location = 1, // NOTE: Second attribute - color
				.binding = 0,
				.format = VK_FORMAT_R32G32B32_SFLOAT,
				.offset = offsetof(Vertex, color),
			},
		};

		// NOTE: Bring 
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
		//       Disable culling to show all faces
		//       Fill triangles, don't draw lines instead
		VkPipelineRasterizationStateCreateInfo raster_info{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
			.polygonMode = VK_POLYGON_MODE_FILL,
			.cullMode = VK_CULL_MODE_NONE,  // Отключаем culling для видимости всех граней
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

		// NOTE: Declare constant memory region visible to vertex and fragment shaders
		VkPushConstantRange push_constants{
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT |
			              VK_SHADER_STAGE_FRAGMENT_BIT,
			.size = sizeof(ShaderConstants),
		};

		// NOTE: Declare external data sources, only push constants this time
		VkPipelineLayoutCreateInfo layout_info{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			.pushConstantRangeCount = 1,
			.pPushConstantRanges = &push_constants,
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

	// Система координат в этом проекте:
	//   X: влево (-) <-- 0 --> вправо (+)
	//   Y: вверх (-) <-- 0 --> вниз (+)
	//   Z: назад (-) <-- 0 --> вперед (+)
	//
	// Основание пирамиды: квадрат 2x2 единицы в плоскости XZ
	//   Расположено на уровне Y = 1.0 (ниже оси XZ, так как Y растет вниз)
	//   Углы основания: от (-1, -1) до (1, 1) по осям X и Z
	//
	// Вершина пирамиды: точка внизу, на Y = -1.0 (на 2 единицы ниже основания)
	//   Находится по центру по осям X и Z (координаты 0, 0)
	//
	
	Vertex vertices[] = {
		// Основание пирамиды (квадрат 2x2)
		// Формат: {{X, Y, Z}, {R, G, B}}
		{{-1.0f, 1.0f, -1.0f}, {1.0f, 0.0f, 0.0f}},  // v0: левый передний угол - красный
		{{1.0f, 1.0f, -1.0f}, {0.0f, 1.0f, 0.0f}},   // v1: правый передний угол - зеленый
		{{1.0f, 1.0f, 1.0f}, {0.0f, 0.0f, 1.0f}},    // v2: правый задний угол - синий
		{{-1.0f, 1.0f, 1.0f}, {1.0f, 1.0f, 0.0f}},   // v3: левый задний угол - желтый
		
		// Вершина пирамиды (внизу, по центру)
		{{0.0f, -1.0f, 0.0f}, {1.0f, 0.0f, 1.0f}},    // v4: вершина пирамиды - фиолетовый
	};

	// Каждые 3 индекса образуют один треугольник
	// Порядок вершин: по часовой стрелке при взгляде снаружи (frontFace = CLOCKWISE)
	// Это важно для правильной работы culling (отсечения невидимых граней)
	//
	// Всего: 6 треугольников = 18 индексов
	//   - 2 треугольника для основания (квадрат разбит на 2 треугольника)
	//   - 4 треугольника для боковых граней (каждая грань = треугольник)
	
	uint32_t indices[] = {
		// Основание пирамиды (2 треугольника, образуют квадрат 2x2)
		// Обход по часовой стрелке при взгляде снизу (со стороны вершины, вверх по Y)
		0, 1, 2,  // Первый треугольник основания: v0 -> v1 -> v2 (правый передний угол)
		0, 2, 3,  // Второй треугольник основания: v0 -> v2 -> v3 (левый задний угол)
		
		// Боковые грани пирамиды (4 треугольника)
		// Каждая грань соединяет 2 соседних угла основания с вершиной (v4)
		// Обход по часовой стрелке при взгляде снаружи пирамиды
		0, 1, 4,  // Передняя грань: v0 -> v1 -> v4 (смотрит вперед по -Z)
		1, 2, 4,  // Правая грань: v1 -> v2 -> v4 (смотрит вправо по +X)
		2, 3, 4,  // Задняя грань: v2 -> v3 -> v4 (смотрит назад по +Z)
		3, 0, 4,  // Левая грань: v3 -> v0 -> v4 (смотрит влево по -X)
	};

	vertex_buffer = createBuffer(sizeof(vertices), vertices,
	                             VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);

	index_buffer = createBuffer(sizeof(indices), indices,
	                            VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
}

void shutdown() {
	VkDevice& device = veekay::app.vk_device;

	// NOTE: Destroy resources here, do not cause leaks in your program!
	destroyBuffer(index_buffer);
	destroyBuffer(vertex_buffer);

	vkDestroyPipeline(device, pipeline, nullptr);
	vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
	vkDestroyShaderModule(device, fragment_shader_module, nullptr);
	vkDestroyShaderModule(device, vertex_shader_module, nullptr);
}

// Здесь обновляется логика анимации и создается UI для управления параметрами
// Параметр time - время в секундах с момента запуска приложения
void update(double time) {
	// Создаем панель управления параметрами пирамид
	ImGui::Begin("Pyramid Controls:");
	
	// Слайдер для изменения масштаба дочерней пирамиды
	ImGui::SliderFloat("Child Pyramid Scale", &child_scale, 0.1f, 1.0f);
	
	// Слайдер для изменения радиуса орбиты дочерней пирамиды
	ImGui::SliderFloat("Orbit Radius", &orbit_radius, 0.5f, 8.0f);
	
	// Чекбокс для автоматического вращения
	ImGui::Checkbox("Auto Rotation", &auto_rotate);
	
	// Если автоматическое вращение выключено, показываем ручной слайдер
	if (!auto_rotate) {
		ImGui::SliderFloat("Rotation Angle", &system_rotation, 0.0f, 2.0f * M_PI, "%.2f");
	}
	
	ImGui::Text("Colors are now interpolated from vertex colors");
	ImGui::End();

	// Панель с отладочной информацией (текущие значения параметров)
	ImGui::Begin("Debug Info:");
	ImGui::Text("System Rotation: %.2f", system_rotation);
	ImGui::Text("Child Scale: %.2f", child_scale);
	ImGui::Text("Orbit Radius: %.2f", orbit_radius);
	ImGui::End();

	// ЛОГИКА АНИМАЦИИ: обновление угла поворота системы
	if (auto_rotate) {
		// Автоматическое вращение: угол = время (1 радиан в секунду)
		// МОЖНО МЕНЯТЬ скорость: например, float(time * 0.5) для медленнее
		// или float(time * 2.0) для быстрее
		system_rotation = float(time);
	}

	// Ограничиваем угол диапазоном [0, 2π) для предотвращения переполнения
	// Это не обязательно, но помогает избежать больших чисел
	system_rotation = std::fmod(system_rotation, 2.0f * M_PI);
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
		// Цвет очистки экрана (фон) в формате RGBA (0.0-1.0)
		// Текущее значение {0.1, 0.1, 0.1} = темно-серый фон
		VkClearValue clear_color{.color = {{0.1f, 0.1f, 0.1f, 1.0f}}};
		
		// Значение очистки буфера глубины (1.0 = максимальная глубина, дальше всего от камеры)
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

	// Используем графический пайплайн для отрисовки треугольников
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

	// Привязываем буферы вершин и индексов
	VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buffer.buffer, &offset);
	vkCmdBindIndexBuffer(cmd, index_buffer.buffer, offset, VK_INDEX_TYPE_UINT32);

	// Матрица проекции преобразует 3D координаты в экранные (2D)
	// Создается один раз и используется для всех объектов в кадре
	Matrix proj_matrix = projection(
		camera_fov,  // Угол обзора камеры 
		float(veekay::app.window_width) / float(veekay::app.window_height),  // Соотношение сторон (автоматически)
		camera_near_plane, camera_far_plane);  // Плоскости отсечения 

		// Очищаем стек матриц перед началом рендеринга
		matrix_stack.clear();

		{
			// СОЗДАНИЕ ЦЕПОЧКИ ТРАНСФОРМАЦИЙ ДЛЯ ПЕРВОЙ ПИРАМИДЫ
			// Порядок применения: translation -> scale -> rotation(X) -> rotation(Z)
			//   - scale({1.0f, 1.0f, 1.0f}): размер пирамиды
			//     {2.0, 2.0, 2.0} = в 2 раза больше, {0.5, 0.5, 0.5} = в 2 раза меньше
			//
			//   - rotation({1.0f, 0.0f, 0.0f}, -0.3f): наклон для 3D вида
			//     -0.3 радиана ≈ -17° - небольшой наклон вокруг X-оси
			//     МОЖНО МЕНЯТЬ на -0.5, -0.8 и т.д. для другого угла обзора
			//
			//   - rotation({0.0f, 0.0f, 1.0f}, system_rotation): вращение вокруг Z-оси
			//     system_rotation меняется автоматически или вручную через UI
			//     Ось {0,0,1} = вертикальная ось (вверх-вниз)
			Matrix static_transform = multiply(
				rotation({0.0f, 0.0f, 1.0f}, system_rotation),  // Вращение вокруг Z-оси (вертикальная)
				multiply(
					rotation({1.0f, 0.0f, 0.0f}, -0.3f),        // Наклон для 3D вида 
					multiply(
						scale({1.0f, 1.0f, 1.0f}),              // Размер 
						translation({-2.0f, 0.0f, 5.0f})        // Позиция: влево на 2, от камеры на 5 
					)
				)
			);

			// Создаем структуру с константами для шейдеров
			// Эти данные передаются в vertex и fragment shader
			ShaderConstants constants{
				.projection = proj_matrix,        // Матрица проекции (общая для всех)
				.transform = static_transform,    // Матрица трансформации этой пирамиды
				.color = {0.0f, 0.0f, 0.0f},     // Не используется, цвета берутся из вершин
			};

			// Передаем константы в шейдеры через push constants
			// Это быстрый способ передачи небольших данных в шейдеры
			vkCmdPushConstants(cmd, pipeline_layout,
			                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
			                   0, sizeof(ShaderConstants), &constants);

			// Команда отрисовки: рисуем 18 индексов (6 треугольников * 3 вершины)
			// Параметры: количество индексов, количество экземпляров, смещение в буфере индексов, смещение в буфере вершин, смещение для инстансинга
			vkCmdDrawIndexed(cmd, 18, 1, 0, 0, 0);
		}

		
		// рендеринг дочерней пирамиды
		{
			// Это позиция, вокруг которой вращается дочерняя пирамида
			Matrix parent_transform = multiply(
				rotation({0.0f, 0.0f, 1.0f}, system_rotation),  // Вращение родителя вокруг Z-оси
				multiply(
					rotation({1.0f, 0.0f, 0.0f}, -0.3f),        // Наклон для 3D вида (такой же как у первой)
					multiply(
						scale({1.0f, 1.0f, 1.0f}),              // Размер родителя (обычно 1.0)
						translation({2.0f, 0.0f, 5.0f})         // Позиция: вправо на 2, от камеры на 5 (МОЖНО МЕНЯТЬ)
					)
				)
			);

			// ДОЧЕРНЯЯ ТРАНСФОРМАЦИЯ (относительно родителя)
			// Применяется ПОСЛЕ родительской трансформации
			// Сначала масштабирование, потом смещение по орбите
			// МОЖНО МЕНЯТЬ orbit_radius для изменения расстояния дочерней пирамиды
			Matrix child_transform = multiply(
				scale({child_scale, child_scale, child_scale}),  // Масштабирование (МОЖНО МЕНЯТЬ через UI)
				translation({orbit_radius, 0.0f, 0.0f})         // Смещение по орбите вдоль X (МОЖНО МЕНЯТЬ через UI)
			);

			// КОМБИНИРОВАНИЕ ТРАНСФОРМАЦИЙ
			// Результат: дочерняя пирамида будет двигаться по орбите вокруг родителя
			// и масштабироваться согласно child_scale
			// Порядок: сначала child_transform, потом parent_transform
			// Это означает: дочерняя трансформация применяется в локальном пространстве родителя
			Matrix combined_transform = multiply(parent_transform, child_transform);

			// Константы для второй пирамиды
			ShaderConstants constants{
				.projection = proj_matrix,           // Та же матрица проекции
				.transform = combined_transform,      // Комбинированная трансформация (родитель + дочерняя)
				.color = {0.0f, 0.0f, 0.0f},          // Не используется
			};

			// Передаем константы в шейдеры
			vkCmdPushConstants(cmd, pipeline_layout,
			                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
			                   0, sizeof(ShaderConstants), &constants);

			// Отрисовываем дочернюю пирамиду (та же геометрия, но другая трансформация)
			vkCmdDrawIndexed(cmd, 18, 1, 0, 0, 0);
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
