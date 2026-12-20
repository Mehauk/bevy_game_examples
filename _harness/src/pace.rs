use std::time::Duration;

use bevy::input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll};
use bevy::prelude::*;
use bevy::window::PresentMode;
use bevy::winit::{UpdateMode, WinitSettings};

use crate::freeze::SimulationFreeze;

#[derive(Resource, Reflect, Debug, Clone)]
#[reflect(Resource, Default)]
pub struct RenderPaceConfig {
    pub idle_before_reactive: f32,
    pub idle_wake: Duration,
    pub idle_wake_blurred: Duration,
    pub active_wake: Duration,
    pub uncapped_default: bool,
}

impl Default for RenderPaceConfig {
    fn default() -> Self {
        Self {
            idle_before_reactive: 2.0,
            idle_wake: Duration::from_millis(500),
            idle_wake_blurred: Duration::from_secs(1),
            active_wake: Duration::from_micros(16_667),
            uncapped_default: false,
        }
    }
}

#[derive(Resource, Default, Reflect, Debug, Clone)]
#[reflect(Resource, Default)]
pub struct RenderPace {
    pub idle_for: f32,
    pub uncapped: bool,
}

#[derive(Resource, Default, Debug, Clone)]
pub struct RenderPaceActivity {
    pub keep_awake: bool,
}

pub struct RenderPacePlugin {
    pub config: RenderPaceConfig,
}

impl RenderPacePlugin {
    pub fn new(config: RenderPaceConfig) -> Self {
        Self { config }
    }
}

impl Default for RenderPacePlugin {
    fn default() -> Self {
        Self::new(RenderPaceConfig::default())
    }
}

impl Plugin for RenderPacePlugin {
    fn build(&self, app: &mut App) {
        app.register_type::<RenderPace>()
            .register_type::<RenderPaceConfig>()
            .insert_resource(self.config.clone())
            .insert_resource(RenderPace {
                uncapped: self.config.uncapped_default,
                ..default()
            })
            .init_resource::<RenderPaceActivity>()
            .init_resource::<WinitSettings>()
            .add_systems(Update, (toggle_uncapped, gate_rendering));
    }
}

pub(crate) fn pace_note(pace: &RenderPace, idle_before_reactive: f32) -> &'static str {
    match (pace.uncapped, pace.idle_for >= idle_before_reactive) {
        (true, true) => " uncapped idle",
        (true, false) => " uncapped",
        (false, true) => " idle",
        (false, false) => "",
    }
}

fn gate_rendering(
    time: Res<Time<Real>>,
    keys: Res<ButtonInput<KeyCode>>,
    motion: Option<Res<AccumulatedMouseMotion>>,
    scroll: Option<Res<AccumulatedMouseScroll>>,
    activity: Option<Res<RenderPaceActivity>>,
    freeze: Option<Res<SimulationFreeze>>,
    config: Res<RenderPaceConfig>,
    mut settings: ResMut<WinitSettings>,
    mut pace: ResMut<RenderPace>,
) {
    let busy = activity.is_some_and(|activity| activity.keep_awake)
        || freeze.is_some_and(|freeze| freeze.stepped_this_frame)
        || keys.get_pressed().len() > 0
        || motion.is_some_and(|motion| motion.delta != Vec2::ZERO)
        || scroll.is_some_and(|scroll| scroll.delta != Vec2::ZERO);
    if busy {
        pace.idle_for = 0.0;
    } else {
        pace.idle_for += time.delta_secs();
    }
    let idle = pace.idle_for >= config.idle_before_reactive;
    settings.focused_mode = if idle {
        UpdateMode::reactive(config.idle_wake)
    } else {
        UpdateMode::Continuous
    };
    settings.unfocused_mode = if idle {
        UpdateMode::reactive_low_power(config.idle_wake_blurred)
    } else {
        UpdateMode::reactive_low_power(config.active_wake)
    };
}

fn toggle_uncapped(
    keys: Res<ButtonInput<KeyCode>>,
    mut windows: Query<&mut Window>,
    mut pace: ResMut<RenderPace>,
) {
    if !keys.just_pressed(KeyCode::F8) {
        return;
    }
    pace.uncapped = !pace.uncapped;
    let mode = if pace.uncapped {
        PresentMode::Immediate
    } else {
        PresentMode::Fifo
    };
    for mut window in &mut windows {
        window.present_mode = mode;
    }
    info!(
        "present mode {}",
        if pace.uncapped { "immediate" } else { "fifo" }
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::time::TimeUpdateStrategy;

    #[test]
    fn an_idle_viewer_stops_redrawing_itself() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(500)))
            .init_resource::<ButtonInput<KeyCode>>()
            .add_plugins(RenderPacePlugin::default());
        app.update();
        assert_eq!(
            app.world().resource::<WinitSettings>().focused_mode,
            UpdateMode::Continuous,
            "a viewer that has just started must keep drawing"
        );
        for _ in 0..6 {
            app.update();
        }
        let config = RenderPaceConfig::default();
        assert_eq!(
            app.world().resource::<WinitSettings>().focused_mode,
            UpdateMode::reactive(config.idle_wake),
            "an idle viewer must stop burning the gpu on identical frames"
        );
        assert_eq!(
            app.world().resource::<WinitSettings>().unfocused_mode,
            UpdateMode::reactive_low_power(config.idle_wake_blurred),
            "an idle viewer behind another window must draw even less often"
        );
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyW);
        app.update();
        assert_eq!(
            app.world().resource::<WinitSettings>().focused_mode,
            UpdateMode::Continuous,
            "the first key has to wake the viewer on the same frame"
        );
        assert_eq!(
            app.world().resource::<WinitSettings>().unfocused_mode,
            UpdateMode::reactive_low_power(config.active_wake),
            "a moving viewer must not throttle the window it is hidden behind"
        );
    }

    #[test]
    fn f8_lets_the_viewer_measure_gpu_cost_without_vsync() {
        let mut app = App::new();
        app.init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<RenderPace>()
            .add_systems(Update, toggle_uncapped);
        let window = app.world_mut().spawn(Window::default()).id();
        app.update();
        assert_eq!(
            app.world().get::<Window>(window).unwrap().present_mode,
            PresentMode::Fifo
        );
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::F8);
        app.update();
        assert_eq!(
            app.world().get::<Window>(window).unwrap().present_mode,
            PresentMode::Immediate,
            "a vsync-locked frame time hides every gpu saving"
        );
        assert!(app.world().resource::<RenderPace>().uncapped);
    }
}
