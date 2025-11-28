#version 450

layout (location = 0) in vec3 f_position;
layout (location = 1) in vec3 f_normal;
layout (location = 2) in vec2 f_uv;

layout (location = 0) out vec4 final_color;

layout (set = 0, binding = 0, std140) uniform SceneUniforms {
	mat4 view_projection;
	vec3 ambient_light; float _pad0;
	vec3 directional_light_direction; float _pad1;
	vec3 directional_light_color;
	float directional_light_enabled;
	vec3 camera_position;
	float _pad2;
	float ambient_light_enabled;
	float _pad3;
} scene;

layout (set = 0, binding = 1, std140) uniform ModelUniforms {
	mat4 model;
	vec3 albedo_color; float _pad0;
	vec3 specular_color; float _pad1;
	float shininess; float _pad2[3];
} material;


layout (set = 1, binding = 0) uniform sampler2D albedo_texture;
layout (set = 1, binding = 1) uniform sampler2D specular_texture;
layout (set = 1, binding = 2) uniform sampler2D emissive_texture;

vec3 applyLighting(vec3 normal, vec3 light_dir, vec3 view_dir, vec3 light_color,
                   vec3 albedo, vec3 specular, float shininess) {
	float diff = max(dot(normal, light_dir), 0.0);
	vec3 halfway = normalize(light_dir + view_dir);
	float spec = pow(max(dot(normal, halfway), 0.0), shininess);
	return (diff * albedo + spec * specular) * light_color;
}


void main() {
	vec3 normal = normalize(f_normal);
	vec3 view_dir = normalize(scene.camera_position - f_position);
	float shininess = max(material.shininess, 1.0);
	
	vec3 albedo_sampled = texture(albedo_texture, f_uv).rgb;
	vec3 albedo = albedo_sampled * material.albedo_color;
	
	vec3 specular_sampled = texture(specular_texture, f_uv).rgb;
	vec3 specular = specular_sampled * material.specular_color;
	
	vec3 emissive_sampled = texture(emissive_texture, f_uv).rgb;
	vec3 emissive = emissive_sampled;
	
	vec3 color = vec3(0.0);
	if (scene.ambient_light_enabled > 0.5) {
		color = scene.ambient_light * albedo;
	}
	color += emissive;

	if (scene.directional_light_enabled > 0.5) {
		vec3 dir_direction = normalize(-scene.directional_light_direction);
		vec3 directional = applyLighting(normal, dir_direction, view_dir, scene.directional_light_color, albedo, specular, shininess);
		color += directional;
	}

	final_color = vec4(color, 1.0);
}
