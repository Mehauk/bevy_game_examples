use bevy::{
    camera_controller::free_camera::FreeCamera, core_pipeline::tonemapping::Tonemapping,
    light::GlobalAmbientLight, pbr::MaterialPlugin, prelude::*,
};
use bevy_shader_kit::{ShaderKitPlugin, SkyAtmosphere, SkyExt, SkyMaterial};
use world_geology::viewer::{FlyCamera, ViewerPlugin};
use world_geology::WorldGeologyPlugin;

fn main() {
    let mut asset_plugin = AssetPlugin::default();
    if let Some(base) = bevy_shader_kit::root_base("assets") {
        asset_plugin.file_path = base.display().to_string().replace('\\', "/");
    }
    let mut app = App::new();
    app.add_plugins(DefaultPlugins.set(asset_plugin))
        .add_plugins(ShaderKitPlugin)
        .add_plugins(WorldGeologyPlugin)
        .add_plugins(ViewerPlugin)
        .add_plugins(MaterialPlugin::<SkyMaterial>::default())
        .insert_resource(GlobalAmbientLight {
            color: Color::srgb(0.6, 0.72, 0.85),
            brightness: 260.0,
            ..default()
        })
        .add_systems(Startup, spawn_scene);
    #[cfg(feature = "standalone")]
    app.add_plugins(bevy_brp_extras::BrpExtrasPlugin::default());
    app.run();
}

fn spawn_scene(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut sky_materials: ResMut<Assets<SkyMaterial>>,
) {
    commands.spawn((
        Name::new("FlyCamera"),
        Camera3d::default(),
        Tonemapping::AcesFitted,
        Projection::Perspective(PerspectiveProjection {
            far: 24000.0,
            ..default()
        }),
        FlyCamera,
        FreeCamera {
            walk_speed: 60.0,
            run_speed: 240.0,
            ..default()
        },
        Transform::from_xyz(0.0, 420.0, 2600.0).looking_at(Vec3::new(0.0, 200.0, -600.0), Vec3::Y),
    ));

    commands.spawn((
        DirectionalLight {
            color: Color::srgb(0.98, 0.95, 0.82),
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(0.0, 0.0, 0.0).looking_at(Vec3::new(0.35, -0.6, -0.25), Vec3::Y),
    ));

    commands.spawn((
        Name::new("SkyBox"),
        Mesh3d(meshes.add(Cuboid::new(2.0, 1.0, 1.0))),
        MeshMaterial3d(sky_materials.add(SkyMaterial {
            base: StandardMaterial {
                cull_mode: None,
                ..default()
            },
            extension: SkyExt {
                atmosphere: SkyAtmosphere {
                    sun_direction: Vec3::new(-0.35, 0.6, 0.25).normalize(),
                    ..default()
                },
            },
        })),
        Transform::from_scale(Vec3::splat(12000.0)),
    ));
}
