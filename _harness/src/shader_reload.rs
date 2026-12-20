use bevy::asset::{AssetServer, Handle};
use bevy::prelude::Assets;
use bevy::shader::Shader;
use bevy_shader_kit::shader_override::install_shader_override;

pub fn shader_file(embedded: &str) -> &str {
    embedded.rsplit('/').next().unwrap_or(embedded)
}

pub fn shader_disk_path(embedded: &str, embedded_prefix: &str, disk_root: &str) -> String {
    match embedded.strip_prefix(embedded_prefix) {
        Some(relative) => format!("{disk_root}/{relative}"),
        None => embedded.to_string(),
    }
}

pub fn read_disk_shader(
    embedded: &str,
    embedded_prefix: &str,
    disk_root: &str,
    missing: &mut Vec<String>,
) -> Option<String> {
    match std::fs::read_to_string(shader_disk_path(embedded, embedded_prefix, disk_root)) {
        Ok(source) => Some(source),
        Err(_) => {
            missing.push(shader_file(embedded).to_string());
            None
        }
    }
}

pub fn override_from_disk(
    shaders: &mut Assets<Shader>,
    embedded: &str,
    embedded_prefix: &str,
    disk_root: &str,
    missing: &mut Vec<String>,
) -> Option<Handle<Shader>> {
    let source = read_disk_shader(embedded, embedded_prefix, disk_root, missing)?;
    Some(install_shader_override(shaders, source, embedded.to_string()))
}

pub fn reload_in_place(
    assets: &AssetServer,
    shaders: &mut Assets<Shader>,
    embedded: &str,
    embedded_prefix: &str,
    disk_root: &str,
    missing: &mut Vec<String>,
) {
    let Some(source) = read_disk_shader(embedded, embedded_prefix, disk_root, missing) else {
        return;
    };
    let handle: Handle<Shader> = assets.load(embedded.to_string());
    let _ = shaders.insert(handle.id(), Shader::from_wesl(source, embedded.to_string()));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_embedded_leaf_names_the_disk_file() {
        assert_eq!(
            shader_file("embedded://world_geology/shaders/voxel/density.wesl"),
            "density.wesl"
        );
        assert_eq!(
            shader_file("embedded://world_geology/shaders/voxel/build_densities.wesl"),
            "build_densities.wesl"
        );
    }

    #[test]
    fn the_disk_path_swaps_only_the_prefix() {
        let path = shader_disk_path(
            "embedded://world_geology/shaders/voxel/density.wesl",
            "embedded://world_geology/",
            "/root/src",
        );
        assert_eq!(path, "/root/src/shaders/voxel/density.wesl");
        let foreign = shader_disk_path("embedded://other/shader.wesl", "embedded://world_geology/", "/root/src");
        assert_eq!(foreign, "embedded://other/shader.wesl");
    }
}
