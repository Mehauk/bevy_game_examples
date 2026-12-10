use bevy::{light::GlobalAmbientLight, pbr::MaterialPlugin, prelude::*};
use bevy_shader_kit::{ShaderKitPlugin, SkyAtmosphere, SkyExt, SkyMaterial};
use world_geology::WorldGeologyPlugin;

#[derive(Component)]
struct FlyCamera;

#[derive(Resource)]
struct FlySpeed {
    meters_per_second: f32,
}

fn main() {
    let mut asset_plugin = AssetPlugin::default();
    if let Some(base) = bevy_shader_kit::root_base("assets") {
        asset_plugin.file_path = base.display().to_string().replace('\\', "/");
    }
    let mut app = App::new();
    app.add_plugins(DefaultPlugins.set(asset_plugin))
        .add_plugins(ShaderKitPlugin)
        .add_plugins(WorldGeologyPlugin)
        .add_plugins(MaterialPlugin::<SkyMaterial>::default())
        .insert_resource(FlySpeed {
            meters_per_second: 60.0,
        })
        .insert_resource(GlobalAmbientLight {
            color: Color::srgb(0.6, 0.72, 0.85),
            brightness: 260.0,
            ..default()
        })
        .add_systems(Startup, spawn_scene)
        .add_systems(Update, fly_camera);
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
        Projection::Perspective(PerspectiveProjection {
            far: 24000.0,
            ..default()
        }),
        FlyCamera,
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

fn fly_camera(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    speed: Res<FlySpeed>,
    mut cameras: Query<&mut Transform, With<FlyCamera>>,
) {
    let dt = time.delta_secs().min(0.05);
    let boost = if keys.pressed(KeyCode::ShiftLeft) {
        4.0
    } else if keys.pressed(KeyCode::ControlLeft) {
        0.25
    } else {
        1.0
    };
    for mut transform in &mut cameras {
        let mut move_dir = Vec3::ZERO;
        if keys.pressed(KeyCode::KeyW) {
            move_dir += *transform.forward();
        }
        if keys.pressed(KeyCode::KeyS) {
            move_dir -= *transform.forward();
        }
        if keys.pressed(KeyCode::KeyD) {
            move_dir += *transform.right();
        }
        if keys.pressed(KeyCode::KeyA) {
            move_dir -= *transform.right();
        }
        if keys.pressed(KeyCode::KeyE) {
            move_dir += Vec3::Y;
        }
        if keys.pressed(KeyCode::KeyQ) {
            move_dir -= Vec3::Y;
        }
        if move_dir != Vec3::ZERO {
            transform.translation += move_dir.normalize() * speed.meters_per_second * boost * dt;
        }
        let mut look = Vec2::ZERO;
        if keys.pressed(KeyCode::ArrowLeft) {
            look.x += 1.0;
        }
        if keys.pressed(KeyCode::ArrowRight) {
            look.x -= 1.0;
        }
        if keys.pressed(KeyCode::ArrowUp) {
            look.y += 1.0;
        }
        if keys.pressed(KeyCode::ArrowDown) {
            look.y -= 1.0;
        }
        if look != Vec2::ZERO {
            transform.rotate_local_y(look.x * 1.2 * dt);
            transform.rotate_local_x(look.y * 1.2 * dt);
        }
    }
}
