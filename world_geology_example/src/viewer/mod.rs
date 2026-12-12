use bevy::prelude::*;

use crate::world::regions::teleport_points;

#[derive(Component)]
pub struct FlyCamera;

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
        app.init_resource::<FlySpeed>()
            .add_systems(Update, (adjust_speed, teleport, fly_camera).chain());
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
