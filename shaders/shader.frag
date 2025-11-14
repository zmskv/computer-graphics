#version 450

layout (location = 0) in vec3 f_position;
layout (location = 1) in vec3 f_normal;
layout (location = 2) in vec2 f_uv;

layout (location = 0) out vec4 final_color;

layout (binding = 0, std140) uniform SceneUniforms {
	mat4 view_projection;
	mat4 view;
	vec4 camera_position;
	vec4 ambient_color;
	vec4 directional_direction_intensity;
	vec4 directional_color;
	vec4 light_counts;
} scene;

layout (binding = 1, std140) uniform ModelUniforms {
	mat4 model;
	vec4 albedo_color;
	vec4 specular_color;
	vec4 material_params;
} material;

struct PointLight {
	vec4 position_intensity; // xyz position, w intensity
	vec4 color_radius; // xyz color, w radius
};

layout (std430, binding = 2) readonly buffer PointLightBuffer {
	PointLight point_lights[];
};

struct SpotLight {
	vec4 position_radius; // xyz position, w radius
	vec4 direction_cos; // xyz direction, w cos(inner)
	vec4 color_falloff; // xyz color*intensity, w cos(outer)
};

layout (std430, binding = 3) readonly buffer SpotLightBuffer {
	SpotLight spot_lights[];
};

vec3 applyLighting(vec3 normal, vec3 light_dir, vec3 view_dir, vec3 light_color, float shininess) {
	float diff = max(dot(normal, light_dir), 0.0);
	vec3 halfway = normalize(light_dir + view_dir);
	float spec = pow(max(dot(normal, halfway), 0.0), shininess);
	return (diff * material.albedo_color.rgb + spec * material.specular_color.rgb) * light_color;
}

vec3 shadePointLight(PointLight light, vec3 normal, vec3 view_dir, vec3 frag_position, float shininess) {
	vec3 offset = light.position_intensity.xyz - frag_position;
	float distance_sq = max(dot(offset, offset), 0.0001);
	float distance = sqrt(distance_sq);
	vec3 light_dir = offset / distance;

	float radius = max(light.color_radius.w, 0.001);
	float fade = clamp(1.0 - distance / radius, 0.0, 1.0);
	if (fade <= 0.0)
		return vec3(0.0);

	float attenuation = (light.position_intensity.w * fade * fade) / distance_sq;
	vec3 radiance = light.color_radius.xyz * attenuation;

	return applyLighting(normal, light_dir, view_dir, radiance, shininess);
}

vec3 shadeSpotLight(SpotLight light, vec3 normal, vec3 view_dir, vec3 frag_position, float shininess) {
	vec3 offset = light.position_radius.xyz - frag_position;
	float distance_sq = max(dot(offset, offset), 0.0001);
	float distance = sqrt(distance_sq);
	vec3 light_dir = offset / distance;

	float radius = max(light.position_radius.w, 0.1);
	float range_fade = clamp(1.0 - distance / radius, 0.0, 1.0);
	if (range_fade <= 0.0)
		return vec3(0.0);

	vec3 direction = normalize(light.direction_cos.xyz);
	float cos_inner = light.direction_cos.w;
	float cos_outer = light.color_falloff.w;
	float theta = dot(-light_dir, direction);
	float smooth_factor = clamp((theta - cos_outer) / max(cos_inner - cos_outer, 0.0001), 0.0, 1.0);
	if (smooth_factor <= 0.0)
		return vec3(0.0);

	float attenuation = (range_fade * range_fade * smooth_factor * smooth_factor) / distance_sq;
	vec3 radiance = light.color_falloff.xyz * attenuation;

	return applyLighting(normal, light_dir, view_dir, radiance, shininess);
}

void main() {
	vec3 normal = normalize(f_normal);
	vec3 view_dir = normalize(scene.camera_position.xyz - f_position);
	float shininess = max(material.material_params.x, 1.0);

	vec3 color = scene.ambient_color.xyz * scene.ambient_color.w * material.albedo_color.rgb;

	vec3 dir_color = scene.directional_color.rgb * scene.directional_direction_intensity.w;
	vec3 dir_direction = normalize(-scene.directional_direction_intensity.xyz);
	vec3 directional = applyLighting(normal, dir_direction, view_dir, dir_color, shininess);
	color += directional;

	uint point_count = uint(scene.light_counts.x + 0.5);
	for (uint i = 0; i < point_count; ++i) {
		color += shadePointLight(point_lights[i], normal, view_dir, f_position, shininess);
	}

	uint spot_count = uint(scene.light_counts.y + 0.5);
	for (uint i = 0; i < spot_count; ++i) {
		color += shadeSpotLight(spot_lights[i], normal, view_dir, f_position, shininess);
	}

	final_color = vec4(color, 1.0f);
}
