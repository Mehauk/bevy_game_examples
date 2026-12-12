use bevy::diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin};
use bevy::gizmos::gizmos::Gizmos;
use bevy::pbr::wireframe::{WireframeConfig, WireframePlugin};
use bevy::prelude::*;

use crate::streaming::GeologyViewer;
use crate::streaming::clipmap::{ClipmapDebugTint, clipmap_config, min_active_level};
use crate::streaming::voxel::{VoxelStreamer, VoxelTelemetry, key_aabb};
use crate::world::regions::{region_name_at, teleport_points};
use crate::{CLIPMAP_LEVELS, MacroWorld};

#[derive(Component)]
pub struct FlyCamera;

#[derive(Component)]
struct HudText;

#[derive(Resource, Default)]
struct DebugModes {
    wireframe: bool,
    block_bounds: bool,
}

#[derive(Resource)]
pub struct FlySpeed {
    pub meters_per_second: f32,
}

impl Default for FlySpeed {
    fn default() -> Self {
        Self {
            meters_per_second: 60.0,
        }
    }
}

const MIN_SPEED: f32 = 5.0;
const MAX_SPEED: f32 = 400.0;

pub struct ViewerPlugin;

impl Plugin for ViewerPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(WireframePlugin::default())
            .init_resource::<FlySpeed>()
            .init_resource::<DebugModes>()
            .add_systems(Startup, spawn_hud)
            .add_systems(Update, (adjust_speed, teleport, fly_camera).chain())
            .add_systems(Update, (toggle_debug_modes, draw_block_bounds))
            .add_systems(Update, update_hud);
    }
}

fn adjust_speed(keys: Res<ButtonInput<KeyCode>>, mut speed: ResMut<FlySpeed>) {
    if keys.pressed(KeyCode::BracketLeft) {
        speed.meters_per_second = (speed.meters_per_second * 0.5).max(MIN_SPEED);
    }
    if keys.pressed(KeyCode::BracketRight) {
        speed.meters_per_second = (speed.meters_per_second * 2.0).min(MAX_SPEED);
    }
}

fn teleport(keys: Res<ButtonInput<KeyCode>>, mut cameras: Query<&mut Transform, With<FlyCamera>>) {
    let points = teleport_points();
    let targets = [
        (KeyCode::Digit1, 0),
        (KeyCode::Digit2, 1),
        (KeyCode::Digit3, 2),
        (KeyCode::Digit4, 3),
        (KeyCode::Digit5, 4),
    ];
    for (key, index) in targets {
        if !keys.just_pressed(key) {
            continue;
        }
        let (name, at) = points[index];
        let _ = name;
        for mut transform in &mut cameras {
            transform.translation = at;
        }
    }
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

fn toggle_debug_modes(
    keys: Res<ButtonInput<KeyCode>>,
    mut modes: ResMut<DebugModes>,
    mut wireframe: ResMut<WireframeConfig>,
    mut tint: ResMut<ClipmapDebugTint>,
) {
    if keys.just_pressed(KeyCode::F2) {
        modes.wireframe = !modes.wireframe;
        wireframe.global = modes.wireframe;
    }
    if keys.just_pressed(KeyCode::F3) {
        modes.block_bounds = !modes.block_bounds;
    }
    if keys.just_pressed(KeyCode::F4) {
        tint.0 = !tint.0;
    }
}

fn draw_block_bounds(modes: Res<DebugModes>, streamer: Res<VoxelStreamer>, mut gizmos: Gizmos) {
    if !modes.block_bounds {
        return;
    }
    for key in &streamer.desired {
        let aabb = key_aabb(*key);
        let mut transform = Transform::from_translation(Vec3::from(aabb.center));
        transform.scale = (aabb.half_extents * 2.0).into();
        gizmos.cube(transform, Color::srgba(1.0, 0.0, 1.0, 0.4));
    }
}

fn spawn_hud(mut commands: Commands) {
    let text = commands
        .spawn((
            HudText,
            Text::default(),
            TextFont::from_font_size(16.0),
            TextColor(Color::srgb(0.8, 1.0, 0.8)),
            Pickable::IGNORE,
        ))
        .id();
    commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(4.0),
                top: Val::Px(4.0),
                flex_direction: FlexDirection::Column,
                padding: UiRect::all(Val::Px(6.0)),
                ..default()
            },
            BackgroundColor(Color::srgba(0.0, 0.0, 0.0, 0.5)),
            Pickable::IGNORE,
        ))
        .add_child(text);
}

fn update_hud(
    diagnostics: Res<DiagnosticsStore>,
    telemetry: Res<VoxelTelemetry>,
    viewer: Res<GeologyViewer>,
    speed: Res<FlySpeed>,
    world: Res<MacroWorld>,
    mut text: Single<&mut Text, With<HudText>>,
) {
    let fps = diagnostics
        .get(&FrameTimeDiagnosticsPlugin::FPS)
        .and_then(|d| d.smoothed())
        .unwrap_or(0.0);
    let ground = world.ground_height(viewer.position.x, viewer.position.z);
    let height = (viewer.position.y - ground).max(1.0);
    let active = CLIPMAP_LEVELS.saturating_sub(min_active_level(height, &clipmap_config()));
    let region = region_name_at(viewer.position.x, viewer.position.z);
    let rendered = format!(
        "fps {fps:.0}   speed {:.0} m/s\nregion {region}   alt {:.0} m\nclipmap levels {active}/{CLIPMAP_LEVELS}\nvoxel pool {} occupied   {} free   empty {} (hits {})\ndrawn {}   skipped {}   evictions {}",
        speed.meters_per_second,
        viewer.position.y,
        telemetry.occupied,
        telemetry.free,
        telemetry.empty_cached,
        telemetry.empty_hits,
        telemetry.drawn,
        telemetry.skipped,
        telemetry.evictions,
    );
    if text.as_str() != rendered {
        **text = Text::from(rendered);
    }
}
