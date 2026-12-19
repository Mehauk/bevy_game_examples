use std::path::PathBuf;

use bevy::{
    camera_controller::free_camera::FreeCamera, core_pipeline::tonemapping::Tonemapping, prelude::*,
};
use bevy_shader_kit::ShaderKitPlugin;
use world_geology::GeologyConfig;
use world_geology::WorldGeologyPlugin;
use world_geology::streaming::GeologyStreamAnchor;
use world_geology::streaming::GeologyStreamConfig;

mod viewer;
#[cfg(test)]
mod wesl_probe;

use viewer::{
    FlyCamera, HORIZON_COLOR, SUN_ILLUMINANCE, SUNLIGHT_DIRECTION, ViewerPlugin, far_plane,
    horizon_haze, open_air_y, sky::sky_box, sky::sky_cubemap, sky_ambient,
};

fn main() {
    let mut asset_plugin = AssetPlugin::default();
    asset_plugin.file_path = asset_root();
    let mut app = App::new();
    app.add_plugins(DefaultPlugins.set(asset_plugin))
        .add_plugins(ShaderKitPlugin)
        .add_plugins(WorldGeologyPlugin)
        .add_plugins(ViewerPlugin)
        .insert_resource(ClearColor(HORIZON_COLOR))
        .insert_resource(sky_ambient())
        .add_systems(Startup, spawn_scene);
    app.add_plugins(bevy_brp_extras::BrpExtrasPlugin::default());
    app.run();
}

fn asset_root() -> String {
    let beside_manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../example_assets");
    let base = bevy_shader_kit::root_base("example_assets").unwrap_or(beside_manifest);
    let absolute = std::path::absolute(&base).unwrap_or(base);
    absolute.display().to_string().replace('\\', "/")
}

fn spawn_scene(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    config: Res<GeologyConfig>,
    stream: Res<GeologyStreamConfig>,
) {
    let horizon = images.add(sky_cubemap());
    let open_air = open_air_y(&config);
    commands.spawn((
        Name::new("FlyCamera"),
        Camera3d::default(),
        horizon_haze(&stream),
        sky_box(horizon),
        Tonemapping::AcesFitted,
        Projection::Perspective(PerspectiveProjection {
            far: far_plane(&stream),
            ..default()
        }),
        FlyCamera,
        GeologyStreamAnchor,
        FreeCamera {
            walk_speed: 60.0,
            run_speed: 240.0,
            ..default()
        },
        Transform::from_xyz(0.0, open_air, 120.0).looking_at(Vec3::new(0.0, 0.0, 0.0), Vec3::Y),
    ));

    commands.spawn((
        DirectionalLight {
            color: Color::srgb(0.98, 0.95, 0.82),
            illuminance: SUN_ILLUMINANCE,
            ..default()
        },
        Transform::from_xyz(0.0, 0.0, 0.0).looking_at(SUNLIGHT_DIRECTION, Vec3::Y),
    ));
}
