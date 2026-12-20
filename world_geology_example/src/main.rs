use bevy::prelude::*;
use example_harness::{
    HarnessConfig, build_app, harness_camera_bundle, lighting::sky_ambient, lighting::sun_light,
};
use world_geology::GeologyConfig;
use world_geology::WorldGeologyPlugin;
use world_geology::streaming::GeologyStreamAnchor;
use world_geology::streaming::GeologyStreamConfig;

mod viewer;
#[cfg(test)]
mod wesl_probe;

use viewer::{
    HORIZON_COLOR, SKY_AMBIENT_ILLUMINANCE, SUN_ILLUMINANCE, ViewerPlugin, far_plane, horizon_haze,
    open_air_y, sky::sky_box, sky::sky_cubemap,
};

fn main() {
    let mut app = build_app(HarnessConfig {
        default_brp_port: None,
        sky_ibl: false,
        ..default()
    });
    app.add_plugins(WorldGeologyPlugin)
        .add_plugins(ViewerPlugin)
        .insert_resource(ClearColor(HORIZON_COLOR))
        .insert_resource(sky_ambient(SKY_AMBIENT_ILLUMINANCE))
        .add_systems(Startup, spawn_scene);
    app.run();
}

fn spawn_scene(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    config: Res<GeologyConfig>,
    stream: Res<GeologyStreamConfig>,
) {
    let horizon = images.add(sky_cubemap());
    let open_air = open_air_y(&config);
    commands.spawn((
        Name::new("FlyCamera"),
        horizon_haze(&stream),
        sky_box(horizon),
        GeologyStreamAnchor,
        harness_camera_bundle(
            60.0,
            far_plane(&stream),
            Transform::from_xyz(0.0, open_air, 120.0).looking_at(Vec3::ZERO, Vec3::Y),
        ),
    ));

    commands.spawn(sun_light(SUN_ILLUMINANCE, false));
}
