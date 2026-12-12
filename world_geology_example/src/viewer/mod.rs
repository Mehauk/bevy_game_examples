use std::f32::consts::FRAC_PI_2;

use bevy::camera_controller::free_camera::{FreeCamera, FreeCameraPlugin, FreeCameraState};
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

const MIN_SPEED: f32 = 5.0;
const MAX_SPEED: f32 = 400.0;
const RUN_RATIO: f32 = 4.0;
const SPEED_STEP: f32 = 1.25;
const LOOK_RADIANS_PER_SECOND: f32 = 1.2;

pub struct ViewerPlugin;

impl Plugin for ViewerPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins((WireframePlugin::default(), FreeCameraPlugin))
            .init_resource::<DebugModes>()
            .add_systems(Startup, spawn_hud)
            .add_systems(Update, (adjust_speed, teleport, arrow_key_look).chain())
            .add_systems(Update, (toggle_debug_modes, draw_block_bounds))
            .add_systems(Update, update_hud);
    }
}

fn adjust_speed(
    keys: Res<ButtonInput<KeyCode>>,
    mut cameras: Query<&mut FreeCamera, With<FlyCamera>>,
) {
    let faster = keys.pressed(KeyCode::BracketRight);
    if faster == keys.pressed(KeyCode::BracketLeft) {
        return;
    }
    let factor = if faster {
        SPEED_STEP
    } else {
        1.0 / SPEED_STEP
    };
    for mut camera in &mut cameras {
        camera.walk_speed = (camera.walk_speed * factor).clamp(MIN_SPEED, MAX_SPEED);
        camera.run_speed = camera.walk_speed * RUN_RATIO;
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

fn arrow_key_look(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    mut cameras: Query<(&mut Transform, &mut FreeCameraState), With<FlyCamera>>,
) {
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
    if look == Vec2::ZERO {
        return;
    }
    let dt = time.delta_secs().min(0.05);
    for (mut transform, mut state) in &mut cameras {
        state.yaw += look.x * LOOK_RADIANS_PER_SECOND * dt;
        state.pitch =
            (state.pitch + look.y * LOOK_RADIANS_PER_SECOND * dt).clamp(-FRAC_PI_2, FRAC_PI_2);
        transform.rotation = Quat::from_euler(EulerRot::ZYX, 0.0, state.yaw, state.pitch);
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
    camera: Single<&FreeCamera, With<FlyCamera>>,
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
        camera.walk_speed,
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
