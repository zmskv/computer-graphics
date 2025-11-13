#version 450

// Этот шейдер выполняется для каждой вершины геометрии
// Его задача: преобразовать 3D координаты вершины в экранные координаты
// и передать цвет вершины в fragment shader для интерполяции

// Эти атрибуты соответствуют структуре Vertex в main.cpp
// location должен совпадать с VkVertexInputAttributeDescription в main.cpp

// Позиция вершины в 3D пространстве (X, Y, Z)
layout (location = 0) in vec3 v_position;

// Цвет вершины в формате RGB (значения 0.0-1.0 для каждого канала)
// Этот цвет будет интерполирован между вершинами в fragment shader
layout (location = 1) in vec3 v_color;

// Эти значения передаются в fragment shader и автоматически интерполируются
// между вершинами треугольника для каждого пикселя

// Интерполированный цвет (передается в fragment shader)
layout (location = 0) out vec3 interpolated_color;

layout (push_constant, std430) uniform ShaderConstants {
	mat4 projection;  // Матрица проекции (преобразует 3D в 2D экранные координаты)
	mat4 transform;   // Матрица трансформации объекта (перемещение, вращение, масштаб)
	vec3 color;       // Универсальный цвет (сейчас не используется, цвета берутся из вершин)
};


void main() {
	vec4 point = vec4(v_position, 1.0f);

	// Матрица transform содержит все трансформации, вычисленные в main.cpp
	// Умножаем матрицу на вектор: transform * point
	vec4 transformed = transform * point;

	// Матрица projection создана функцией projection() в main.cpp
	// Значения в clip space: x,y в [-1, 1] для видимых объектов
	vec4 projected = projection * transformed;

	// Этот цвет будет автоматически интерполирован между вершинами треугольника
	// Каждый пиксель треугольника получит свой цвет на основе расстояния до вершин
	interpolated_color = v_color;

	gl_Position = projected;
}
