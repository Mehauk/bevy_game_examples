use bevy::{
    camera_controller::free_camera::FreeCamera, core_pipeline::tonemapping::Tonemapping,
    light::GlobalAmbientLight, prelude::*,
};
use bevy_shader_kit::ShaderKitPlugin;
use world_geology::viewer::{FlyCamera, HORIZON_COLOR, ViewerPlugin, horizon_haze};
use world_geology::{TerrainKitPlugin, WorldGeologyPlugin};

fn main() {
    let mut asset_plugin = AssetPlugin::default();
    if let Some(base) = bevy_shader_kit::root_base("assets") {
        asset_plugin.file_path = base.display().to_string().replace('\\', "/");
    }
    let mut app = App::new();
    app.add_plugins(DefaultPlugins.set(asset_plugin))
        .add_plugins(ShaderKitPlugin)
        .add_plugins(TerrainKitPlugin)
        .add_plugins(WorldGeologyPlugin)
        .add_plugins(ViewerPlugin)
        .insert_resource(ClearColor(HORIZON_COLOR))
        .insert_resource(GlobalAmbientLight {
            color: Color::srgb(0.6, 0.72, 0.85),
            brightness: 700.0,
            ..default()
        })
        .add_systems(Startup, spawn_scene);
    #[cfg(feature = "standalone")]
    app.add_plugins(bevy_brp_extras::BrpExtrasPlugin::default());
    app.run();
}

fn spawn_scene(mut commands: Commands) {
    commands.spawn((
        Name::new("FlyCamera"),
        Camera3d::default(),
        horizon_haze(),
        Tonemapping::AcesFitted,
        Projection::Perspective(PerspectiveProjection {
            far: 2000.0,
            ..default()
        }),
        FlyCamera,
        FreeCamera {
            walk_speed: 60.0,
            run_speed: 240.0,
            ..default()
        },
        Transform::from_xyz(0.0, 120.0, 120.0).looking_at(Vec3::new(0.0, 0.0, 0.0), Vec3::Y),
    ));

    commands.spawn((
        DirectionalLight {
            color: Color::srgb(0.98, 0.95, 0.82),
            illuminance: 7000.0,
            ..default()
        },
        Transform::from_xyz(0.0, 0.0, 0.0).looking_at(Vec3::new(0.35, -0.6, -0.25), Vec3::Y),
    ));
}
