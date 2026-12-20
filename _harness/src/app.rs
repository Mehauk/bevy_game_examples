use std::path::PathBuf;

use bevy::camera::primitives::Aabb;
use bevy::gltf::{
    GltfExtras, GltfMaterialExtras, GltfMaterialName, GltfMeshExtras, GltfMeshName,
    GltfSceneExtras, GltfSceneName,
};
use bevy::light::EnvironmentMapLight;
use bevy::prelude::*;
use bevy_brp_extras::BrpExtrasPlugin;

use crate::camera::{SpeedLimits, TeleportAnchors};
use crate::debug::{DebugModes, HarnessHud};
use crate::freeze::SimulationFreeze;
use crate::pace::RenderPace;

pub fn asset_root() -> String {
    let beside_manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../example_assets");
    let base = bevy_shader_kit::root_base("example_assets").unwrap_or(beside_manifest);
    let absolute = std::path::absolute(&base).unwrap_or(base);
    absolute.display().to_string().replace('\\', "/")
}

pub fn default_plugins() -> impl PluginGroup {
    DefaultPlugins.set(AssetPlugin {
        file_path: asset_root(),
        ..default()
    })
}

pub fn add_brp_extras(app: &mut App, default_port: Option<u16>) {
    let port = std::env::var("BRP_EXTRAS_PORT")
        .ok()
        .and_then(|value| value.parse::<u16>().ok())
        .or(default_port);
    match port {
        Some(port) => {
            app.add_plugins(BrpExtrasPlugin::with_port(port));
        }
        None => {
            app.add_plugins(BrpExtrasPlugin::default());
        }
    }
}

pub fn register_common_types(app: &mut App) {
    app.register_type::<Transform>()
        .register_type::<TransformTreeChanged>()
        .register_type::<GlobalTransform>()
        .register_type::<Name>()
        .register_type::<Children>()
        .register_type::<ChildOf>()
        .register_type::<Visibility>()
        .register_type::<InheritedVisibility>()
        .register_type::<ViewVisibility>()
        .register_type::<Aabb>()
        .register_type::<Mesh3d>()
        .register_type::<MeshMaterial3d<StandardMaterial>>()
        .register_type::<EnvironmentMapLight>()
        .register_type::<GltfExtras>()
        .register_type::<GltfSceneExtras>()
        .register_type::<GltfSceneName>()
        .register_type::<GltfMeshExtras>()
        .register_type::<GltfMeshName>()
        .register_type::<GltfMaterialExtras>()
        .register_type::<GltfMaterialName>()
        .register_type::<SimulationFreeze>()
        .register_type::<DebugModes>()
        .register_type::<HarnessHud>()
        .register_type::<RenderPace>()
        .register_type::<SpeedLimits>()
        .register_type::<TeleportAnchors>();
}
