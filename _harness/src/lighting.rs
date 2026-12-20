use bevy::light::GlobalAmbientLight;
use bevy::prelude::*;

pub const SUNLIGHT_DIRECTION: Vec3 = Vec3::new(0.35, -0.6, -0.25);
pub const SUNLIGHT_COLOR: Color = Color::srgb(0.98, 0.95, 0.82);
pub const SKY_AMBIENT_COLOR: Color = Color::srgb(0.6, 0.72, 0.85);

pub fn sun_light(illuminance: f32, shadow_maps_enabled: bool) -> (DirectionalLight, Transform) {
    (
        DirectionalLight {
            color: SUNLIGHT_COLOR,
            illuminance,
            shadow_maps_enabled,
            ..default()
        },
        Transform::from_xyz(0.0, 0.0, 0.0).looking_at(SUNLIGHT_DIRECTION, Vec3::Y),
    )
}

pub fn sky_ambient(brightness: f32) -> GlobalAmbientLight {
    GlobalAmbientLight {
        color: SKY_AMBIENT_COLOR,
        brightness,
        ..default()
    }
}
