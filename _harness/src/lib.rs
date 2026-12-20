pub mod app;
pub mod camera;
pub mod debug;
pub mod freeze;
pub mod lighting;
pub mod pace;
pub mod shader_reload;
pub mod sky_ibl;

use bevy::diagnostic::FrameTimeDiagnosticsPlugin;
use bevy::prelude::*;

pub use app::{add_brp_extras, asset_root, default_plugins, register_common_types};
pub use camera::{
    HarnessCamera, HarnessCameraPlugin, SpeedLimits, TeleportAnchors, harness_camera_bundle,
};
pub use debug::{DebugModes, DebugPlugin, HarnessHud, HudRoot, HudText};
pub use freeze::{FreezePlugin, SimulationFreeze, SimulationSystems, simulation_active};
pub use lighting::{SKY_AMBIENT_COLOR, SUNLIGHT_COLOR, SUNLIGHT_DIRECTION, sky_ambient, sun_light};
pub use pace::{RenderPace, RenderPaceActivity, RenderPaceConfig, RenderPacePlugin};
pub use sky_ibl::{SKY_IBL_PER_LUX, SkyIblPlugin, SkySample, sky_cubemap};

pub struct HarnessConfig {
    pub default_brp_port: Option<u16>,
    pub freeze: SimulationFreeze,
    pub speed_limits: SpeedLimits,
    pub idle_pacing: Option<RenderPaceConfig>,
    pub show_hud: bool,
    pub sky_ibl: bool,
}

impl Default for HarnessConfig {
    fn default() -> Self {
        Self {
            default_brp_port: None,
            freeze: SimulationFreeze::from_env(),
            speed_limits: SpeedLimits::default(),
            idle_pacing: Some(RenderPaceConfig::default()),
            show_hud: true,
            sky_ibl: false,
        }
    }
}

pub struct HarnessPlugin {
    config: HarnessConfig,
}

impl HarnessPlugin {
    pub fn new(config: HarnessConfig) -> Self {
        Self { config }
    }
}

impl Plugin for HarnessPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(bevy_shader_kit::ShaderKitPlugin)
            .add_plugins(bevy::camera_controller::free_camera::FreeCameraPlugin)
            .add_plugins(FrameTimeDiagnosticsPlugin::default())
            .add_plugins(FreezePlugin::new(self.config.freeze.clone()))
            .add_plugins(HarnessCameraPlugin::new(self.config.speed_limits.clone()))
            .add_plugins(DebugPlugin::new(self.config.show_hud));
        app::add_brp_extras(app, self.config.default_brp_port);
        if let Some(pacing) = self.config.idle_pacing.clone() {
            app.add_plugins(RenderPacePlugin::new(pacing));
        }
        if self.config.sky_ibl {
            app.add_plugins(SkyIblPlugin);
        }
        app::register_common_types(app);
    }
}

pub fn build_app(config: HarnessConfig) -> App {
    let mut app = App::new();
    app.add_plugins(app::default_plugins())
        .add_plugins(HarnessPlugin::new(config));
    app
}
