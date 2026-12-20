use std::f32::consts::FRAC_PI_2;

use bevy::camera_controller::free_camera::{FreeCamera, FreeCameraState};
use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::prelude::*;

use crate::freeze::SimulationFreeze;

#[derive(Component)]
pub struct HarnessCamera;

#[derive(Resource, Reflect, Debug, Clone, PartialEq)]
#[reflect(Resource, Default)]
pub struct SpeedLimits {
    pub min: f32,
    pub max: f32,
    pub run_ratio: f32,
    pub step: f32,
}

impl Default for SpeedLimits {
    fn default() -> Self {
        Self {
            min: 5.0,
            max: 400.0,
            run_ratio: 4.0,
            step: 1.25,
        }
    }
}

#[derive(Resource, Reflect, Debug, Default, Clone, PartialEq)]
#[reflect(Resource, Default)]
pub struct TeleportAnchors(pub Vec<(KeyCode, Vec3, Option<Vec3>)>);

pub fn harness_camera_bundle(
    walk_speed: f32,
    far: f32,
    transform: Transform,
) -> impl Bundle {
    (
        HarnessCamera,
        Camera3d::default(),
        Tonemapping::AcesFitted,
        Projection::Perspective(PerspectiveProjection { far, ..default() }),
        FreeCamera {
            walk_speed,
            run_speed: walk_speed * 4.0,
            ..default()
        },
        transform,
    )
}

pub struct HarnessCameraPlugin {
    speed_limits: SpeedLimits,
}

impl HarnessCameraPlugin {
    pub fn new(speed_limits: SpeedLimits) -> Self {
        Self { speed_limits }
    }
}

impl Default for HarnessCameraPlugin {
    fn default() -> Self {
        Self::new(SpeedLimits::default())
    }
}

impl Plugin for HarnessCameraPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ButtonInput<KeyCode>>()
            .register_type::<SpeedLimits>()
            .register_type::<TeleportAnchors>()
            .insert_resource(self.speed_limits.clone())
            .init_resource::<TeleportAnchors>()
            .add_systems(Update, (adjust_speed, teleport, arrow_key_look));
    }
}

fn adjust_speed(
    keys: Res<ButtonInput<KeyCode>>,
    limits: Res<SpeedLimits>,
    mut cameras: Query<&mut FreeCamera, With<HarnessCamera>>,
) {
    let faster = keys.pressed(KeyCode::BracketRight);
    if faster == keys.pressed(KeyCode::BracketLeft) {
        return;
    }
    let factor = if faster {
        limits.step
    } else {
        1.0 / limits.step
    };
    for mut camera in &mut cameras {
        camera.walk_speed = (camera.walk_speed * factor).clamp(limits.min, limits.max);
        camera.run_speed = camera.walk_speed * limits.run_ratio;
    }
}

fn teleport(
    keys: Res<ButtonInput<KeyCode>>,
    anchors: Option<Res<TeleportAnchors>>,
    mut cameras: Query<&mut Transform, With<HarnessCamera>>,
) {
    let Some(anchors) = anchors else {
        return;
    };
    for (key, position, look_at) in anchors.0.iter() {
        if !keys.just_pressed(*key) {
            continue;
        }
        for mut transform in &mut cameras {
            transform.translation = *position;
            if let Some(target) = look_at {
                transform.look_at(*target, Vec3::Y);
            }
        }
    }
}

const LOOK_RADIANS_PER_SECOND: f32 = 1.2;

fn arrow_key_look(
    time: Res<Time<Real>>,
    keys: Res<ButtonInput<KeyCode>>,
    freeze: Option<Res<SimulationFreeze>>,
    mut cameras: Query<(&mut Transform, &mut FreeCameraState), With<HarnessCamera>>,
) {
    if freeze.is_some_and(|freeze| freeze.frozen && freeze.freeze_camera) {
        return;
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

#[cfg(test)]
mod tests {
    use super::*;

    fn camera_app(anchors: TeleportAnchors) -> (App, Entity) {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .add_plugins(HarnessCameraPlugin::default())
            .insert_resource(anchors)
            .insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_millis(500),
            ));
        let camera = app
            .world_mut()
            .spawn((HarnessCamera, FreeCamera::default(), Transform::default()))
            .id();
        (app, camera)
    }

    #[test]
    fn pressing_a_teleport_key_moves_the_camera() {
        let (mut app, camera) = camera_app(TeleportAnchors(vec![(
            KeyCode::Digit2,
            Vec3::new(-160.0, 240.0, 0.0),
            None,
        )]));
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Digit2);
        app.update();
        let placed = app.world().get::<Transform>(camera).expect("one camera");
        assert_eq!(placed.translation, Vec3::new(-160.0, 240.0, 0.0));
    }

    #[test]
    fn a_teleport_anchor_can_also_turn_to_face_a_landmark() {
        let (mut app, camera) = camera_app(TeleportAnchors(vec![(
            KeyCode::Digit1,
            Vec3::new(0.0, 10.0, 100.0),
            Some(Vec3::new(0.0, 10.0, 0.0)),
        )]));
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Digit1);
        app.update();
        let placed = app.world().get::<Transform>(camera).expect("one camera");
        let forward = placed.rotation * Vec3::NEG_Z;
        assert!(forward.dot(Vec3::NEG_Z) > 0.99, "the camera faces its target");
    }

    #[test]
    fn brackets_bracket_the_walk_speed_between_the_limits() {
        let (mut app, camera) = camera_app(TeleportAnchors::default());
        for _ in 0..40 {
            app.world_mut()
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::BracketRight);
            app.update();
            app.world_mut()
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::BracketRight);
        }
        let rig = app.world().get::<FreeCamera>(camera).expect("one camera");
        assert_eq!(rig.walk_speed, 400.0, "the ceiling holds");
        assert_eq!(rig.run_speed, 400.0 * 4.0, "run follows walk");
        for _ in 0..80 {
            app.world_mut()
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::BracketLeft);
            app.update();
            app.world_mut()
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::BracketLeft);
        }
        let rig = app.world().get::<FreeCamera>(camera).expect("one camera");
        assert_eq!(rig.walk_speed, 5.0, "the floor holds");
    }

    #[test]
    fn arrow_keys_turn_the_camera_on_real_time() {
        let (mut app, camera) = camera_app(TeleportAnchors::default());
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::ArrowRight);
        app.update();
        let turned = app
            .world()
            .get::<Transform>(camera)
            .expect("one camera")
            .rotation;
        assert_ne!(turned, Quat::IDENTITY, "the camera looked right");
    }
}
