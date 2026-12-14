use bevy::{
    camera_controller::free_camera::FreeCamera, core_pipeline::tonemapping::Tonemapping,
    light::{GlobalAmbientLight, NotShadowCaster},
    pbr::MaterialPlugin,
    prelude::*,
};
use bevy_shader_kit::{ShaderKitPlugin, SkyAtmosphere, SkyExt, SkyMaterial};
use world_geology::TerrainKitPlugin;
use world_geology::viewer::{FlyCamera, ViewerPlugin};
use world_geology::{CLIPMAP_LEVELS, SEA_LEVEL, WORLD_SIZE, WorldGeologyPlugin, grid_span};

const SKYBOX_HALF_EXTENT: f32 = grid_span(CLIPMAP_LEVELS - 1) * 0.5 + 250.0;
const VIEW_DEPTH: f32 = SKYBOX_HALF_EXTENT * 1.75;

#[derive(Component)]
struct SkyDome;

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
        .add_plugins(MaterialPlugin::<SkyMaterial>::default())
        .insert_resource(GlobalAmbientLight {
            color: Color::srgb(0.6, 0.72, 0.85),
            brightness: 1500.0,
            ..default()
        })
        .add_systems(Startup, spawn_scene)
        .add_systems(Update, keep_sky_centred_on_the_camera);
    #[cfg(feature = "standalone")]
    app.add_plugins(bevy_brp_extras::BrpExtrasPlugin::default());
    app.run();
}

fn spawn_scene(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut sky_materials: ResMut<Assets<SkyMaterial>>,
    mut sea_materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.spawn((
        Name::new("FlyCamera"),
        Camera3d::default(),
        Tonemapping::AcesFitted,
        Projection::Perspective(PerspectiveProjection {
            far: VIEW_DEPTH,
            ..default()
        }),
        FlyCamera,
        FreeCamera {
            walk_speed: 60.0,
            run_speed: 240.0,
            ..default()
        },
        Transform::from_xyz(250.0, 240.0, -2350.0)
            .looking_at(Vec3::new(-350.0, 200.0, -2450.0), Vec3::Y),
    ));

    commands.spawn((
        DirectionalLight {
            color: Color::srgb(0.98, 0.95, 0.82),
            illuminance: 12000.0,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(0.0, 0.0, 0.0).looking_at(Vec3::new(0.35, -0.6, -0.25), Vec3::Y),
    ));

    commands.spawn((
        Name::new("SeaOfGhosts"),
        Mesh3d(
            meshes.add(
                Plane3d::default()
                    .mesh()
                    .size(WORLD_SIZE, WORLD_SIZE)
                    .subdivisions(1),
            ),
        ),
        MeshMaterial3d(sea_materials.add(StandardMaterial {
            base_color: Color::srgba(0.04, 0.16, 0.24, 0.72),
            perceptual_roughness: 0.12,
            alpha_mode: AlphaMode::Blend,
            cull_mode: None,
            ..default()
        })),
        Transform::from_xyz(0.0, SEA_LEVEL, 0.0),
        NotShadowCaster,
    ));

    commands.spawn((
        Name::new("SkyDome"),
        SkyDome,
        Mesh3d(meshes.add(Cuboid::new(2.0, 2.0, 2.0))),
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
        Transform::from_scale(Vec3::splat(SKYBOX_HALF_EXTENT)),
        NotShadowCaster,
    ));
}

fn keep_sky_centred_on_the_camera(
    camera: Single<&GlobalTransform, With<Camera3d>>,
    mut dome: Single<&mut Transform, With<SkyDome>>,
) {
    dome.translation = camera.translation();
}
