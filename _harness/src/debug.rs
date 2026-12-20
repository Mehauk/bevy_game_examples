use bevy::camera_controller::free_camera::FreeCamera;
use bevy::diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin};
use bevy::pbr::wireframe::{WireframeConfig, WireframePlugin};
use bevy::prelude::*;

use crate::camera::HarnessCamera;
use crate::freeze::SimulationFreeze;
use crate::pace::{RenderPace, RenderPaceConfig, pace_note};

#[derive(Resource, Reflect, Default, Debug, Clone)]
#[reflect(Resource, Default)]
pub struct DebugModes {
    pub wireframe: bool,
}

#[derive(Resource, Reflect, Debug, Clone)]
#[reflect(Resource, Default)]
pub struct HarnessHud {
    pub visible: bool,
    pub sections: Vec<(String, String)>,
}

impl Default for HarnessHud {
    fn default() -> Self {
        Self {
            visible: true,
            sections: Vec::new(),
        }
    }
}

impl HarnessHud {
    pub fn set_section(&mut self, key: &'static str, body: String) {
        if let Some(entry) = self.sections.iter_mut().find(|(k, _)| k == key) {
            entry.1 = body;
        } else {
            self.sections.push((key.to_string(), body));
        }
    }

    pub fn clear_section(&mut self, key: &'static str) {
        self.sections.retain(|(k, _)| k != key);
    }
}

#[derive(Component)]
pub struct HudRoot;

#[derive(Component)]
pub struct HudText;

pub struct DebugPlugin {
    show_hud: bool,
}

impl DebugPlugin {
    pub fn new(show_hud: bool) -> Self {
        Self { show_hud }
    }
}

impl Default for DebugPlugin {
    fn default() -> Self {
        Self::new(true)
    }
}

impl Plugin for DebugPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(WireframePlugin::default())
            .register_type::<DebugModes>()
            .register_type::<HarnessHud>()
            .init_resource::<DebugModes>()
            .init_resource::<HarnessHud>()
            .add_systems(Update, toggle_debug_keys);
        if self.show_hud {
            app.add_systems(Startup, spawn_hud)
                .add_systems(Update, update_hud);
        }
    }
}

fn toggle_debug_keys(
    keys: Res<ButtonInput<KeyCode>>,
    mut modes: ResMut<DebugModes>,
    mut hud: ResMut<HarnessHud>,
    mut wireframe: ResMut<WireframeConfig>,
) {
    if keys.just_pressed(KeyCode::F1) {
        hud.visible = !hud.visible;
    }
    if keys.just_pressed(KeyCode::F2) {
        modes.wireframe = !modes.wireframe;
        wireframe.global = modes.wireframe;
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
            HudRoot,
            Visibility::default(),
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
    hud: Res<HarnessHud>,
    modes: Res<DebugModes>,
    freeze: Option<Res<SimulationFreeze>>,
    pace: Option<Res<RenderPace>>,
    pace_config: Option<Res<RenderPaceConfig>>,
    diagnostics: Option<Res<DiagnosticsStore>>,
    cameras: Query<(&FreeCamera, &Transform), With<HarnessCamera>>,
    mut roots: Query<&mut Visibility, With<HudRoot>>,
    mut texts: Query<&mut Text, With<HudText>>,
) {
    for mut visibility in &mut roots {
        *visibility = if hud.visible {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
    }
    let Ok(mut text) = texts.single_mut() else {
        return;
    };
    let fps = diagnostics
        .as_ref()
        .and_then(|store| store.get(&FrameTimeDiagnosticsPlugin::FPS))
        .and_then(|fps| fps.smoothed())
        .unwrap_or(0.0);
    let speed = cameras
        .single()
        .ok()
        .map(|(camera, _)| format!("   speed {:.0} m/s", camera.walk_speed))
        .unwrap_or_default();
    let note = match (pace.as_deref(), pace_config.as_deref()) {
        (Some(pace), Some(config)) => pace_note(pace, config.idle_before_reactive),
        _ => "",
    };
    let mut rendered = format!("fps {fps:.0}{note}{speed}");
    if let Some(freeze) = freeze.filter(|freeze| freeze.frozen) {
        rendered = format!(
            "{rendered}\nFROZEN   t={:.3}s   sim_frame={}   fixed_steps={}   [F5 resume | F10 step]",
            freeze.frozen_elapsed_secs, freeze.sim_frames, freeze.fixed_steps
        );
    }
    if modes.wireframe {
        rendered = format!("{rendered}\ndebug wireframe");
    }
    let mut sections = hud.sections.clone();
    sections.sort_by(|a, b| a.0.cmp(&b.0));
    for (_, body) in sections {
        if !body.is_empty() {
            rendered = format!("{rendered}\n{body}");
        }
    }
    if text.as_str() != rendered {
        *text = Text::from(rendered);
    }
}
