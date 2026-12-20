use std::time::Duration;

use bevy::camera_controller::free_camera::FreeCameraState;
use bevy::prelude::*;
use bevy::time::{TimePlugin, TimeSystems};

use crate::camera::HarnessCamera;

#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct SimulationSystems;

pub fn simulation_active(freeze: Res<SimulationFreeze>) -> bool {
    !freeze.frozen || freeze.stepped_this_frame
}

#[derive(Resource, Reflect, Debug, Clone)]
#[reflect(Resource, Default)]
pub struct SimulationFreeze {
    pub frozen: bool,
    pub step_frames: u32,
    pub match_fixed_timestep: bool,
    pub step_secs: f32,
    pub freeze_after_frames: Option<u64>,
    pub freeze_at_elapsed: Option<f32>,
    pub freeze_camera: bool,
    pub sim_frames: u64,
    pub fixed_steps: u64,
    pub frozen_elapsed_secs: f32,
    pub stepped_this_frame: bool,
}

impl Default for SimulationFreeze {
    fn default() -> Self {
        Self {
            frozen: false,
            step_frames: 0,
            match_fixed_timestep: true,
            step_secs: 1.0 / 60.0,
            freeze_after_frames: None,
            freeze_at_elapsed: None,
            freeze_camera: false,
            sim_frames: 0,
            fixed_steps: 0,
            frozen_elapsed_secs: 0.0,
            stepped_this_frame: false,
        }
    }
}

impl SimulationFreeze {
    pub fn from_env() -> Self {
        let mut freeze = Self::default();
        if env_flag("HARNESS_FROZEN") {
            freeze.frozen = true;
        }
        if let Some(frames) = env_number::<u64>("HARNESS_FREEZE_AFTER_FRAMES") {
            freeze.freeze_after_frames = Some(frames);
        }
        if let Some(secs) = env_number::<f32>("HARNESS_FREEZE_AT_SECS") {
            freeze.freeze_at_elapsed = Some(secs);
        }
        if let Some(secs) = env_number::<f32>("HARNESS_STEP_SECS") {
            freeze.match_fixed_timestep = false;
            freeze.step_secs = secs;
        }
        if env_flag("HARNESS_FREEZE_CAMERA") {
            freeze.freeze_camera = true;
        }
        freeze
    }
}

fn env_flag(key: &str) -> bool {
    matches!(std::env::var(key).ok().as_deref(), Some("1") | Some("true"))
}

fn env_number<T: std::str::FromStr>(key: &str) -> Option<T> {
    std::env::var(key).ok().and_then(|value| value.parse().ok())
}

#[derive(Clone)]
pub struct FreezePlugin {
    freeze: SimulationFreeze,
}

impl FreezePlugin {
    pub fn new(freeze: SimulationFreeze) -> Self {
        Self { freeze }
    }
}

impl Default for FreezePlugin {
    fn default() -> Self {
        Self::new(SimulationFreeze::default())
    }
}

impl Plugin for FreezePlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<TimePlugin>() {
            app.add_plugins(TimePlugin);
        }
        app.register_type::<SimulationFreeze>()
            .insert_resource(self.freeze.clone())
            .init_resource::<ButtonInput<KeyCode>>()
            .configure_sets(Update, SimulationSystems.run_if(simulation_active))
            .configure_sets(FixedUpdate, SimulationSystems.run_if(simulation_active))
            .add_systems(First, drive_freeze_clock.after(TimeSystems))
            .add_systems(FixedUpdate, count_fixed_steps)
            .add_systems(Update, (handle_freeze_keys, sync_camera_freeze).chain());
        if self.freeze.frozen {
            app.world_mut().resource_mut::<Time<Virtual>>().pause();
        }
    }
}

fn drive_freeze_clock(
    mut freeze: ResMut<SimulationFreeze>,
    mut virtual_time: ResMut<Time<Virtual>>,
    mut fixed_time: ResMut<Time<Fixed>>,
    mut generic_time: ResMut<Time>,
) {
    if !freeze.frozen {
        let due = freeze
            .freeze_after_frames
            .is_some_and(|frames| freeze.sim_frames >= frames)
            || freeze
                .freeze_at_elapsed
                .is_some_and(|secs| virtual_time.elapsed_secs() >= secs);
        if due {
            freeze.frozen = true;
            freeze.freeze_after_frames = None;
            freeze.freeze_at_elapsed = None;
        }
    }
    if !freeze.frozen {
        freeze.stepped_this_frame = false;
        if virtual_time.is_paused() {
            virtual_time.unpause();
        }
        freeze.sim_frames += 1;
    } else if freeze.step_frames > 0 {
        freeze.step_frames -= 1;
        freeze.stepped_this_frame = true;
        freeze.sim_frames += 1;
        let dt = if freeze.match_fixed_timestep {
            fixed_time.timestep()
        } else {
            Duration::from_secs_f32(freeze.step_secs.max(1e-6))
        };
        if freeze.match_fixed_timestep {
            let overstep = fixed_time.overstep();
            fixed_time.discard_overstep(overstep);
        }
        virtual_time.pause();
        virtual_time.advance_by(dt);
        *generic_time = virtual_time.as_generic();
    } else {
        freeze.stepped_this_frame = false;
        virtual_time.pause();
        if virtual_time.delta() != Duration::ZERO {
            virtual_time.advance_by(Duration::ZERO);
            *generic_time = virtual_time.as_generic();
        }
    }
    freeze.frozen_elapsed_secs = virtual_time.elapsed_secs();
}

fn count_fixed_steps(mut freeze: ResMut<SimulationFreeze>) {
    freeze.fixed_steps += 1;
}

fn handle_freeze_keys(
    keys: Res<ButtonInput<KeyCode>>,
    mut freeze: ResMut<SimulationFreeze>,
    mut virtual_time: ResMut<Time<Virtual>>,
) {
    if keys.just_pressed(KeyCode::F5) {
        freeze.frozen = !freeze.frozen;
        if freeze.frozen {
            virtual_time.pause();
        } else {
            virtual_time.unpause();
        }
    }
    if keys.just_pressed(KeyCode::F10) {
        if freeze.frozen {
            freeze.step_frames += 1;
        } else {
            freeze.frozen = true;
            virtual_time.pause();
        }
    }
}

fn sync_camera_freeze(
    freeze: Res<SimulationFreeze>,
    mut cameras: Query<&mut FreeCameraState, With<HarnessCamera>>,
) {
    let enabled = !(freeze.frozen && freeze.freeze_camera);
    for mut state in &mut cameras {
        state.enabled = enabled;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::camera_controller::free_camera::FreeCamera;
    use bevy::time::TimeUpdateStrategy;

    #[derive(Resource, Default)]
    struct SimCount {
        update_runs: u32,
        fixed_runs: u32,
    }

    fn count_update(mut count: ResMut<SimCount>) {
        count.update_runs += 1;
    }

    fn count_fixed(mut count: ResMut<SimCount>) {
        count.fixed_runs += 1;
    }

    fn freeze_app(freeze: SimulationFreeze, tick: Duration) -> App {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .add_plugins(FreezePlugin::new(freeze))
            .insert_resource(TimeUpdateStrategy::ManualDuration(tick))
            .init_resource::<SimCount>()
            .add_systems(Update, count_update.in_set(SimulationSystems))
            .add_systems(FixedUpdate, count_fixed.in_set(SimulationSystems));
        app
    }

    fn virtual_time(app: &App) -> Time<Virtual> {
        *app.world().resource::<Time<Virtual>>()
    }

    #[test]
    fn freeze_pauses_virtual_time_and_blocks_fixed_update() {
        let mut app = freeze_app(
            SimulationFreeze {
                frozen: true,
                ..default()
            },
            Duration::from_millis(100),
        );
        for _ in 0..10 {
            app.update();
        }
        let time = virtual_time(&app);
        assert_eq!(time.elapsed(), Duration::ZERO);
        assert_eq!(time.delta(), Duration::ZERO);
        let world = app.world();
        assert_eq!(world.resource::<SimulationFreeze>().fixed_steps, 0);
        assert_eq!(world.resource::<SimCount>().update_runs, 0);
        assert_eq!(world.resource::<SimCount>().fixed_runs, 0);
    }

    #[test]
    fn single_step_advances_exactly_one_fixed_frame_and_re_freezes() {
        let mut app = freeze_app(
            SimulationFreeze {
                frozen: true,
                ..default()
            },
            Duration::from_millis(100),
        );
        app.world_mut()
            .resource_mut::<SimulationFreeze>()
            .step_frames = 1;
        app.update();
        {
            let world = app.world();
            let time = virtual_time(&app);
            assert_eq!(time.elapsed(), Time::<Fixed>::default().timestep());
            assert_eq!(world.resource::<SimulationFreeze>().fixed_steps, 1);
            assert_eq!(world.resource::<SimCount>().update_runs, 1);
            assert_eq!(world.resource::<SimCount>().fixed_runs, 1);
            let freeze = world.resource::<SimulationFreeze>();
            assert!(freeze.frozen);
            assert_eq!(freeze.step_frames, 0);
        }
        for _ in 0..3 {
            app.update();
        }
        let world = app.world();
        assert_eq!(virtual_time(&app).elapsed(), Time::<Fixed>::default().timestep());
        assert_eq!(world.resource::<SimulationFreeze>().fixed_steps, 1);
        assert_eq!(world.resource::<SimCount>().update_runs, 1);
        assert_eq!(world.resource::<SimCount>().fixed_runs, 1);
    }

    #[test]
    fn freeze_after_frames_and_freeze_at_elapsed_auto_freeze() {
        let mut app = freeze_app(
            SimulationFreeze {
                freeze_after_frames: Some(3),
                ..default()
            },
            Duration::from_millis(10),
        );
        for _ in 0..3 {
            app.update();
        }
        assert!(!app.world().resource::<SimulationFreeze>().frozen);
        app.update();
        {
            let freeze = app.world().resource::<SimulationFreeze>();
            assert!(freeze.frozen);
            assert_eq!(freeze.sim_frames, 3);
            assert_eq!(freeze.freeze_after_frames, None);
        }
        let held = virtual_time(&app).elapsed();
        for _ in 0..4 {
            app.update();
        }
        assert_eq!(virtual_time(&app).elapsed(), held);

        let mut app = freeze_app(
            SimulationFreeze {
                freeze_at_elapsed: Some(0.1),
                ..default()
            },
            Duration::from_millis(50),
        );
        for _ in 0..6 {
            app.update();
        }
        {
            let freeze = app.world().resource::<SimulationFreeze>();
            assert!(freeze.frozen);
            assert_eq!(freeze.freeze_at_elapsed, None);
            assert!((freeze.frozen_elapsed_secs - 0.1).abs() < 1e-6);
        }
        let held = virtual_time(&app).elapsed();
        for _ in 0..4 {
            app.update();
        }
        assert_eq!(virtual_time(&app).elapsed(), held);
    }

    #[test]
    fn f5_and_f10_control_freeze_and_step() {
        let mut app = freeze_app(SimulationFreeze::default(), Duration::from_millis(50));
        app.update();
        assert!(!app.world().resource::<SimulationFreeze>().frozen);

        press(&mut app, KeyCode::F5);
        assert!(app.world().resource::<SimulationFreeze>().frozen);
        let held = virtual_time(&app).elapsed();
        let runs = app.world().resource::<SimCount>().update_runs;
        app.update();
        assert_eq!(virtual_time(&app).elapsed(), held);
        assert_eq!(app.world().resource::<SimCount>().update_runs, runs);

        release(&mut app, KeyCode::F5);
        press(&mut app, KeyCode::F10);
        app.update();
        {
            let world = app.world();
            assert!(world.resource::<SimulationFreeze>().frozen);
            assert_eq!(world.resource::<SimCount>().update_runs, runs + 1);
        }
        release(&mut app, KeyCode::F10);

        press(&mut app, KeyCode::F5);
        assert!(!app.world().resource::<SimulationFreeze>().frozen);
        let before = virtual_time(&app).elapsed();
        app.update();
        assert!(virtual_time(&app).elapsed() > before);
    }

    fn press(app: &mut App, key: KeyCode) {
        app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(key);
        app.update();
        let mut input = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        input.release(key);
        input.clear_just_pressed(key);
        input.clear_just_released(key);
    }

    fn release(app: &mut App, key: KeyCode) {
        app.world_mut().resource_mut::<ButtonInput<KeyCode>>().release(key);
    }

    #[test]
    fn camera_look_works_while_frozen_unless_freeze_camera_is_set() {
        let mut app = freeze_app(
            SimulationFreeze {
                frozen: true,
                ..default()
            },
            Duration::from_millis(500),
        );
        app.add_plugins(crate::camera::HarnessCameraPlugin::default());
        let camera = app
            .world_mut()
            .spawn((HarnessCamera, FreeCamera::default(), Transform::default()))
            .id();
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::ArrowRight);
        app.update();
        let turned = app.world().get::<Transform>(camera).unwrap().rotation;
        assert_ne!(turned, Quat::IDENTITY, "the camera looks around a frozen frame");
        assert!(
            app.world()
                .get::<FreeCameraState>(camera)
                .unwrap()
                .enabled,
            "the free camera stays live while frozen"
        );

        let mut app = freeze_app(
            SimulationFreeze {
                frozen: true,
                freeze_camera: true,
                ..default()
            },
            Duration::from_millis(500),
        );
        app.add_plugins(crate::camera::HarnessCameraPlugin::default());
        let camera = app
            .world_mut()
            .spawn((HarnessCamera, FreeCamera::default(), Transform::default()))
            .id();
        app.update();
        assert!(
            !app.world()
                .get::<FreeCameraState>(camera)
                .unwrap()
                .enabled,
            "freeze_camera locks the free camera"
        );
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::ArrowRight);
        app.update();
        assert_eq!(
            app.world().get::<Transform>(camera).unwrap().rotation,
            Quat::IDENTITY,
            "and the arrow keys cannot turn it"
        );
    }
}
