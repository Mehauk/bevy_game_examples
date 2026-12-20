use std::collections::HashMap;

use bevy::camera_controller::free_camera::FreeCamera;
use bevy::gizmos::gizmos::Gizmos;
use bevy::pbr::{DistanceFog, FogFalloff};
use bevy::prelude::*;
use bevy::shader::Shader;
use example_harness::shader_reload::{override_from_disk, reload_in_place};
use example_harness::{HarnessCamera, HarnessHud, RenderPaceActivity, TeleportAnchors};

use world_geology::marching_cubes::{
    BUILD_COLUMNS_SHADER_PATH, BUILD_DENSITIES_SHADER_PATH, BUILD_LANDMASS_SHADER_PATH,
    COLLISION_SHADER_PATH, CollisionProbeQueue, CollisionReply,
    CollisionRequest, MEGA_INDEX_BYTES, MEGA_VERTEX_BYTES, MC_CELLS_SHADER_PATH,
    MC_INDICES_SHADER_PATH, MC_PREP_INDIRECT_SHADER_PATH, MC_VERTICES_SHADER_PATH,
    VoxelBuildHealth, VoxelBuildQueue, VoxelShaders,
};
use world_geology::GeologyConfig;
use world_geology::streaming::GeologyStreamConfig;
use world_geology::streaming::GeologyViewer;
use world_geology::streaming::voxel::{VoxelStreamer, key_aabb};

pub mod sky;

#[derive(Resource, Default)]
struct GeologyDebugModes {
    block_bounds: bool,
    ground_collision: bool,
}

#[derive(Resource, Default)]
pub struct DensityHotReload {
    pub message: String,
}

#[derive(Clone, Copy)]
struct ProbeTag {
    entity: Entity,
    pushed_out: bool,
}

#[derive(Resource, Default)]
pub struct GroundProbe {
    floors: HashMap<Entity, f32>,
    tags: HashMap<u32, ProbeTag>,
}

impl GroundProbe {
    pub fn floor(&self, entity: Entity) -> Option<f32> {
        self.floors.get(&entity).copied()
    }
}

const SHADER_ASSET_ROOT: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/../../modules/world_geology/src");
const EMBEDDED_PREFIX: &str = "embedded://world_geology/";
const DENSITY_LIBRARY_SHADER: &str = "embedded://world_geology/shaders/voxel/density.wesl";
const LANDMASS_LIBRARY_SHADER: &str = "embedded://world_geology/shaders/voxel/landmass.wesl";
const AO_LIBRARY_SHADER: &str = "embedded://world_geology/shaders/voxel/ao.wesl";
const COLLISION_LIBRARY_SHADER: &str = "embedded://world_geology/shaders/voxel/collision.wesl";
const TRIPLANAR_LIBRARY_SHADER: &str = "embedded://world_geology/shaders/shading/triplanar.wesl";
const GEOLOGY_SHADE_LIBRARY_SHADER: &str =
    "embedded://world_geology/shaders/shading/geology_shade.wesl";

const HOT_LIBRARIES: [&str; 6] = [
    DENSITY_LIBRARY_SHADER,
    LANDMASS_LIBRARY_SHADER,
    AO_LIBRARY_SHADER,
    COLLISION_LIBRARY_SHADER,
    TRIPLANAR_LIBRARY_SHADER,
    GEOLOGY_SHADE_LIBRARY_SHADER,
];

const EYE_HEIGHT: f32 = 3.0;
const GROUND_REACH: f32 = 64.0;
const PUSHED_TAG_BASE: u32 = 1024;

const TELEPORT_ANCHORS: [Vec2; 3] = [
    Vec2::new(0.0, 0.0),
    Vec2::new(-160.0, 0.0),
    Vec2::new(450.0, -450.0),
];
const OPEN_AIR_SLACK: f32 = 24.0;

pub fn open_air_y(config: &GeologyConfig) -> f32 {
    config.stream_ceiling() + OPEN_AIR_SLACK
}

pub fn geology_anchors(config: &GeologyConfig) -> Vec<(KeyCode, Vec3, Option<Vec3>)> {
    TELEPORT_ANCHORS
        .iter()
        .zip([KeyCode::Digit1, KeyCode::Digit2, KeyCode::Digit3])
        .map(|(anchor, key)| (key, Vec3::new(anchor.x, open_air_y(config), anchor.y), None))
        .collect()
}

pub const HORIZON_COLOR: Color = Color::srgb(0.50, 0.64, 0.82);
pub const HAZE_TRANSMITTANCE_AT_FADE: f32 = 0.15;
pub const HAZE_CLEAR_METRES: f32 = 32.0;
pub const FAR_OVER_REACH: f32 = 4.0;
pub const SUN_ILLUMINANCE: f32 = 9500.0;
pub const SKY_AMBIENT_ILLUMINANCE: f32 = 1200.0;

pub fn haze_density(fade_inner: f32) -> f32 {
    (-HAZE_TRANSMITTANCE_AT_FADE.ln()).sqrt() / fade_inner
}

pub fn haze_transmittance(density: f32, metres: f32) -> f32 {
    let optical_depth = density * metres;
    (-(optical_depth * optical_depth)).exp()
}

pub fn horizon_haze(stream: &GeologyStreamConfig) -> DistanceFog {
    DistanceFog {
        color: HORIZON_COLOR,
        directional_light_color: Color::srgba(1.0, 0.95, 0.85, 0.5),
        directional_light_exponent: 30.0,
        falloff: FogFalloff::ExponentialSquared {
            density: haze_density(stream.fade_inner),
        },
    }
}

pub fn far_plane(stream: &GeologyStreamConfig) -> f32 {
    stream.radius * FAR_OVER_REACH
}

pub struct ViewerPlugin;

impl Plugin for ViewerPlugin {
    fn build(&self, app: &mut App) {
        let anchors = TeleportAnchors(geology_anchors(app.world().resource::<GeologyConfig>()));
        app.insert_resource(anchors)
            .init_resource::<GeologyDebugModes>()
            .init_resource::<DensityHotReload>()
            .init_resource::<GroundProbe>()
            .init_resource::<ArenaLog>()
            .add_systems(
                Update,
                (
                    collect_ground_probes,
                    probe_ground_below_cameras,
                    keep_camera_above_ground,
                )
                    .chain(),
            )
            .add_systems(
                Update,
                (
                    toggle_debug_modes,
                    regenerate_on_demand,
                    reload_density_shaders,
                    draw_block_bounds,
                    update_render_activity,
                ),
            )
            .add_systems(Update, (publish_geology_hud, log_arena));
    }
}

fn update_render_activity(
    streamer: Res<VoxelStreamer>,
    mut activity: ResMut<RenderPaceActivity>,
) {
    activity.keep_awake = streamer
        .desired
        .iter()
        .any(|key| !streamer.pool.is_finished(*key));
}

fn toggle_debug_modes(
    keys: Res<ButtonInput<KeyCode>>,
    mut modes: ResMut<GeologyDebugModes>,
) {
    if keys.just_pressed(KeyCode::F3) {
        modes.block_bounds = !modes.block_bounds;
    }
    if keys.just_pressed(KeyCode::F7) {
        modes.ground_collision = !modes.ground_collision;
    }
}

fn regenerate_on_demand(
    keys: Res<ButtonInput<KeyCode>>,
    mut streamer: ResMut<VoxelStreamer>,
    mut status: ResMut<DensityHotReload>,
) {
    if !keys.just_pressed(KeyCode::F6) {
        return;
    }
    streamer.invalidate();
    status.message = "terrain rebuilt from scratch".to_string();
}

fn reload_density_shaders(
    keys: Res<ButtonInput<KeyCode>>,
    assets: Res<AssetServer>,
    mut shaders: ResMut<Assets<Shader>>,
    mut voxel: ResMut<VoxelShaders>,
    mut status: ResMut<DensityHotReload>,
) {
    if !keys.just_pressed(KeyCode::F9) {
        return;
    }
    let mut missing: Vec<String> = Vec::new();
    for embedded in HOT_LIBRARIES {
        reload_in_place(
            &assets,
            &mut shaders,
            embedded,
            EMBEDDED_PREFIX,
            SHADER_ASSET_ROOT,
            &mut missing,
        );
    }
    let landmass =
        override_from_disk(&mut shaders, BUILD_LANDMASS_SHADER_PATH, EMBEDDED_PREFIX, SHADER_ASSET_ROOT, &mut missing);
    let columns =
        override_from_disk(&mut shaders, BUILD_COLUMNS_SHADER_PATH, EMBEDDED_PREFIX, SHADER_ASSET_ROOT, &mut missing);
    let density =
        override_from_disk(&mut shaders, BUILD_DENSITIES_SHADER_PATH, EMBEDDED_PREFIX, SHADER_ASSET_ROOT, &mut missing);
    let cells =
        override_from_disk(&mut shaders, MC_CELLS_SHADER_PATH, EMBEDDED_PREFIX, SHADER_ASSET_ROOT, &mut missing);
    let prep = override_from_disk(
        &mut shaders,
        MC_PREP_INDIRECT_SHADER_PATH,
        EMBEDDED_PREFIX,
        SHADER_ASSET_ROOT,
        &mut missing,
    );
    let vertices =
        override_from_disk(&mut shaders, MC_VERTICES_SHADER_PATH, EMBEDDED_PREFIX, SHADER_ASSET_ROOT, &mut missing);
    let indices =
        override_from_disk(&mut shaders, MC_INDICES_SHADER_PATH, EMBEDDED_PREFIX, SHADER_ASSET_ROOT, &mut missing);
    let collision =
        override_from_disk(&mut shaders, COLLISION_SHADER_PATH, EMBEDDED_PREFIX, SHADER_ASSET_ROOT, &mut missing);
    if !missing.is_empty() {
        status.message = format!("F9 could not read {}", missing.join(", "));
        return;
    }
    let (Some(landmass), Some(columns), Some(density), Some(cells), Some(prep)) =
        (landmass, columns, density, cells, prep)
    else {
        return;
    };
    let (Some(vertices), Some(indices), Some(collision)) = (vertices, indices, collision) else {
        return;
    };
    voxel.landmass = landmass;
    voxel.columns = columns;
    voxel.density = density;
    voxel.cells = cells;
    voxel.prep = prep;
    voxel.vertices = vertices;
    voxel.indices = indices;
    voxel.collision = collision;
    status.message = "density.wesl reloaded".to_string();
}

fn probe_ground_below_cameras(
    modes: Res<GeologyDebugModes>,
    cameras: Query<(Entity, &Transform), With<HarnessCamera>>,
    mut queue: ResMut<CollisionProbeQueue>,
    mut probe: ResMut<GroundProbe>,
) {
    if !modes.ground_collision {
        queue.publish(Vec::new());
        return;
    }
    let mut requests = Vec::new();
    probe.tags.clear();
    for (index, (entity, transform)) in cameras.iter().enumerate() {
        let slot = index as u32;
        probe.tags.insert(slot, ProbeTag { entity, pushed_out: false });
        probe.tags.insert(
            PUSHED_TAG_BASE + slot,
            ProbeTag { entity, pushed_out: true },
        );
        requests.push(CollisionRequest::march(
            transform.translation,
            Vec3::NEG_Y,
            GROUND_REACH,
            slot,
        ));
        requests.push(CollisionRequest::push_out(
            transform.translation,
            EYE_HEIGHT,
            PUSHED_TAG_BASE + slot,
        ));
    }
    queue.publish(requests);
}

fn floors_from(tags: &HashMap<u32, ProbeTag>, answers: &[CollisionReply]) -> HashMap<Entity, f32> {
    let mut floors: HashMap<Entity, f32> = HashMap::new();
    for reply in answers {
        let Some(tag) = tags.get(&reply.tag).copied() else {
            continue;
        };
        if !reply.hit() {
            continue;
        }
        let floor = reply.position().y + if tag.pushed_out { 0.0 } else { EYE_HEIGHT };
        let held = floors.entry(tag.entity).or_insert(floor);
        *held = held.max(floor);
    }
    floors
}

fn collect_ground_probes(mut queue: ResMut<CollisionProbeQueue>, mut probe: ResMut<GroundProbe>) {
    let answers = queue.take_answers();
    if answers.is_empty() {
        return;
    }
    probe.floors = floors_from(&probe.tags, &answers);
}

fn keep_camera_above_ground(
    modes: Res<GeologyDebugModes>,
    probe: Res<GroundProbe>,
    mut cameras: Query<(Entity, &mut Transform), With<HarnessCamera>>,
) {
    if !modes.ground_collision {
        return;
    }
    for (entity, mut transform) in &mut cameras {
        let Some(floor) = probe.floor(entity) else {
            continue;
        };
        transform.translation.y = transform.translation.y.max(floor);
    }
}

fn draw_block_bounds(
    modes: Res<GeologyDebugModes>,
    viewer: Res<GeologyViewer>,
    streamer: Res<VoxelStreamer>,
    mut gizmos: Gizmos,
) {
    if !modes.block_bounds {
        return;
    }
    let origin = viewer.render_origin.as_vec3();
    for key in &streamer.desired {
        let aabb = key_aabb(*key);
        let mut transform = Transform::from_translation(Vec3::from(aabb.center) - origin);
        transform.scale = (aabb.half_extents * 2.0).into();
        gizmos.cube(transform, Color::srgba(1.0, 0.0, 1.0, 0.4));
    }
}

fn mebibytes(bytes: u64) -> f32 {
    bytes as f32 / (1024.0 * 1024.0)
}

#[derive(Resource, Default)]
struct ArenaLog {
    next_at: f32,
    last: VoxelBuildHealth,
}

fn log_arena(clock: Res<Time>, queue: Res<VoxelBuildQueue>, mut log: ResMut<ArenaLog>) {
    let health = queue.health();
    if clock.elapsed_secs() < log.next_at {
        return;
    }
    log.next_at = clock.elapsed_secs() + 1.0;
    let last = log.last;
    if last.resident == health.resident
        && last.vertex_bytes == health.vertex_bytes
        && last.index_bytes == health.index_bytes
        && last.build_slots == health.build_slots
        && last.stalled == health.stalled
        && last.drawn == health.drawn
    {
        return;
    }
    log.last = health;
    info!(
        "arena {} meshes   verts {:.1}/{} MiB   indices {:.1}/{} MiB   build slots {} busy   stalled {}   drawn {} skipped {}   pipelines {} views {}",
        health.resident,
        mebibytes(health.vertex_bytes),
        mebibytes(MEGA_VERTEX_BYTES),
        mebibytes(health.index_bytes),
        mebibytes(MEGA_INDEX_BYTES),
        health.build_slots,
        health.stalled,
        health.drawn,
        health.skipped,
        health.pipelines_ready,
        health.views_ready,
    );
}

fn publish_geology_hud(
    streamer: Res<VoxelStreamer>,
    queue: Res<VoxelBuildQueue>,
    viewer: Res<GeologyViewer>,
    camera: Single<(Entity, &FreeCamera), With<HarnessCamera>>,
    modes: Res<GeologyDebugModes>,
    reload: Res<DensityHotReload>,
    probe: Res<GroundProbe>,
    mut hud: ResMut<HarnessHud>,
) {
    let (entity, _) = *camera;
    let health = queue.health();
    let mut rendered = format!(
        "altitude {:.0} m\nvoxel pool {} occupied   {} free   empty {} (hits {})\nqueued {}   dispatched {}   drawn {}   skipped {}   evictions {}\nbuild pipelines {} {}   views {}   in flight {}\narena {} meshes   verts {:.1}/{:.1} MiB   indices {:.1}/{:.1} MiB   build slots {} busy   stalled {}",
        viewer.world_position.y,
        streamer.pool.occupied_slots(),
        streamer.pool.free_slots(),
        streamer.pool.empty_cache_len(),
        streamer.pool.empty_cache_hits(),
        streamer.to_build.len(),
        health.dispatched,
        health.drawn,
        health.skipped,
        streamer.pool.evictions(),
        health.pipelines_ready,
        health.blocked_pipeline,
        health.views_ready,
        health.in_flight,
        health.resident,
        mebibytes(health.vertex_bytes),
        mebibytes(MEGA_VERTEX_BYTES),
        mebibytes(health.index_bytes),
        mebibytes(MEGA_INDEX_BYTES),
        health.build_slots,
        health.stalled,
    );
    rendered = format!("{rendered}{}", mode_line(&modes));
    if modes.ground_collision {
        let probed = probe
            .floor(entity)
            .map(|floor| format!("{:.0}", floor - EYE_HEIGHT))
            .unwrap_or_else(|| "out of reach".to_string());
        rendered = format!("{rendered}\nprobed ground {probed} m");
    }
    if !reload.message.is_empty() {
        rendered = format!("{rendered}\n{}", reload.message);
    }
    hud.set_section("geology", rendered);
}

fn mode_line(modes: &GeologyDebugModes) -> String {
    let mut active: Vec<&str> = Vec::new();
    if modes.block_bounds {
        active.push("bounds");
    }
    if modes.ground_collision {
        active.push("collision");
    }
    if active.is_empty() {
        return String::new();
    }
    format!("\ndebug {}", active.join(" "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use example_harness::shader_reload::shader_disk_path;

    const HOT_RELOADED: [&str; 14] = [
        DENSITY_LIBRARY_SHADER,
        LANDMASS_LIBRARY_SHADER,
        AO_LIBRARY_SHADER,
        COLLISION_LIBRARY_SHADER,
        TRIPLANAR_LIBRARY_SHADER,
        GEOLOGY_SHADE_LIBRARY_SHADER,
        BUILD_COLUMNS_SHADER_PATH,
        BUILD_LANDMASS_SHADER_PATH,
        BUILD_DENSITIES_SHADER_PATH,
        MC_CELLS_SHADER_PATH,
        MC_PREP_INDIRECT_SHADER_PATH,
        MC_VERTICES_SHADER_PATH,
        MC_INDICES_SHADER_PATH,
        COLLISION_SHADER_PATH,
    ];

    #[test]
    fn every_hot_reloaded_shader_lies_beside_its_embedded_copy() {
        for embedded in HOT_RELOADED {
            let path = shader_disk_path(embedded, EMBEDDED_PREFIX, SHADER_ASSET_ROOT);
            assert!(std::path::Path::new(&path).is_file(), "{path} is missing");
        }
    }

    #[test]
    fn pressing_f9_installs_the_disk_shaders() {
        bevy::tasks::IoTaskPool::get_or_init(Default::default);
        let mut app = App::new();
        app.add_plugins(AssetPlugin::default())
            .init_asset::<Shader>()
            .init_resource::<VoxelShaders>()
            .init_resource::<DensityHotReload>()
            .init_resource::<ButtonInput<KeyCode>>();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::F9);
        let reload = app.world_mut().register_system(reload_density_shaders);
        app.world_mut().run_system(reload).unwrap();
        let world = app.world();
        assert_eq!(
            world.resource::<DensityHotReload>().message,
            "density.wesl reloaded"
        );
        assert!(world.resource::<VoxelShaders>().density.is_uuid());
        assert!(world.resource::<VoxelShaders>().vertices.is_uuid());
    }

    use world_geology::marching_cubes::{PROBE_PUSH_OUT, PROBE_RAYMARCH};

    fn reply(tag: u32, y: f32, hit: bool) -> CollisionReply {
        CollisionReply {
            position_and_hit: vec4(0.0, y, 0.0, if hit { 1.0 } else { 0.0 }),
            normal_and_depth: vec4(0.0, 1.0, 0.0, 1.0),
            tag,
            pad: 0,
        }
    }

    fn tags_for(entity: Entity) -> HashMap<u32, ProbeTag> {
        HashMap::from([
            (0, ProbeTag { entity, pushed_out: false }),
            (
                PUSHED_TAG_BASE,
                ProbeTag { entity, pushed_out: true },
            ),
        ])
    }

    #[test]
    fn a_camera_asks_for_its_surface_and_its_push_out() {
        let mut app = App::new();
        app.world_mut()
            .spawn((HarnessCamera, Transform::from_xyz(10.0, 240.0, -30.0)));
        app.init_resource::<CollisionProbeQueue>()
            .init_resource::<GroundProbe>()
            .insert_resource(GeologyDebugModes {
                ground_collision: true,
                ..default()
            });
        let probe = app.world_mut().register_system(probe_ground_below_cameras);
        app.world_mut().run_system(probe).unwrap();
        let requested = &app.world().resource::<CollisionProbeQueue>().requested;
        assert_eq!(requested.len(), 2);
        assert_eq!(requested[0].mode, PROBE_RAYMARCH);
        assert_eq!(requested[0].origin_and_radius, vec4(10.0, 240.0, -30.0, 0.0));
        assert_eq!(
            requested[0].direction_and_reach,
            vec4(0.0, -1.0, 0.0, GROUND_REACH)
        );
        assert_eq!(requested[1].mode, PROBE_PUSH_OUT);
        assert_eq!(requested[1].origin_and_radius.w, EYE_HEIGHT);
        assert_eq!(app.world().resource::<GroundProbe>().tags.len(), 2);
    }

    #[test]
    fn collision_off_asks_the_gpu_for_nothing() {
        let mut app = App::new();
        app.world_mut().spawn((HarnessCamera, Transform::default()));
        app.init_resource::<CollisionProbeQueue>()
            .init_resource::<GroundProbe>()
            .init_resource::<GeologyDebugModes>();
        let probe = app.world_mut().register_system(probe_ground_below_cameras);
        app.world_mut().run_system(probe).unwrap();
        assert!(app.world().resource::<CollisionProbeQueue>().requested.is_empty());
    }

    #[test]
    fn a_surface_reply_holds_the_camera_at_its_eye_height() {
        let entity = Entity::from_raw_u32(7).expect("a packed entity index");
        let floors = floors_from(&tags_for(entity), &[reply(0, 200.0, true)]);
        assert_eq!(floors.get(&entity), Some(&(200.0 + EYE_HEIGHT)));
    }

    #[test]
    fn a_pushed_reply_is_already_clear_of_the_ground() {
        let entity = Entity::from_raw_u32(7).expect("a packed entity index");
        let floors = floors_from(&tags_for(entity), &[reply(PUSHED_TAG_BASE, 260.0, true)]);
        assert_eq!(floors.get(&entity), Some(&260.0));
    }

    #[test]
    fn a_miss_carries_no_floor() {
        let entity = Entity::from_raw_u32(7).expect("a packed entity index");
        let floors = floors_from(&tags_for(entity), &[reply(0, 0.0, false), reply(PUSHED_TAG_BASE, 0.0, false)]);
        assert!(floors.is_empty());
    }

    #[test]
    fn a_fresher_batch_replaces_the_floor_it_answered() {
        let entity = Entity::from_raw_u32(7).expect("a packed entity index");
        let tags = tags_for(entity);
        let high = floors_from(&tags, &[reply(0, 300.0, true)]);
        assert_eq!(high.get(&entity), Some(&(300.0 + EYE_HEIGHT)));
        let low = floors_from(&tags, &[reply(0, 10.0, true)]);
        assert_eq!(low.get(&entity), Some(&(10.0 + EYE_HEIGHT)));
    }

    #[test]
    fn only_a_probed_camera_is_lifted() {
        let mut app = App::new();
        let probed = app
            .world_mut()
            .spawn((HarnessCamera, Transform::from_xyz(0.0, 5.0, 0.0)))
            .id();
        let unprobed = app
            .world_mut()
            .spawn((HarnessCamera, Transform::from_xyz(0.0, 5.0, 0.0)))
            .id();
        app.init_resource::<GroundProbe>().insert_resource(GeologyDebugModes {
            ground_collision: true,
            ..default()
        });
        app.world_mut()
            .resource_mut::<GroundProbe>()
            .floors
            .insert(probed, 42.0);
        let lift = app.world_mut().register_system(keep_camera_above_ground);
        app.world_mut().run_system(lift).unwrap();
        let world = app.world();
        assert_eq!(
            world.entity(probed).get::<Transform>().unwrap().translation.y,
            42.0
        );
        assert_eq!(
            world.entity(unprobed).get::<Transform>().unwrap().translation.y,
            5.0
        );
    }

    #[test]
    fn the_teleport_points_start_in_open_air() {
        let config = GeologyConfig::default();
        let params = &config.params;
        let crest = params.surface_level + PLATEAU_Y + relief_envelope(1.0, params);
        assert!(
            open_air_y(&config) > crest,
            "the camera would spawn inside the tallest landform the relief can build, \
             whose top is {crest}"
        );
    }

    #[test]
    fn every_teleport_anchor_waits_in_open_air() {
        let config = GeologyConfig::default();
        let anchors = geology_anchors(&config);
        let keys: Vec<KeyCode> = anchors.iter().map(|(key, ..)| *key).collect();
        assert_eq!(
            keys,
            vec![KeyCode::Digit1, KeyCode::Digit2, KeyCode::Digit3],
            "the viewer's three teleport keys are 1, 2 and 3"
        );
        for (_, at, _) in &anchors {
            assert_eq!(at.y, open_air_y(&config), "an anchor inside the rock teleports the camera into a wall");
        }
        assert_eq!(anchors[1].1, Vec3::new(-160.0, open_air_y(&config), 0.0));
    }

    use world_geology::marching_cubes::{BLOCK_METRES, PLATEAU_Y, relief_envelope};
    use world_geology::streaming::GeologyStreamConfig;
    use crate::wesl_probe::VOXEL_RENDER;

    #[test]
    fn the_haze_fades_into_the_sky_it_shares() {
        let fog = horizon_haze(&GeologyStreamConfig::default());
        assert_eq!(
            fog.color.to_srgba().to_hex(),
            HORIZON_COLOR.to_srgba().to_hex(),
            "terrain that hazes to another colour than the sky leaves a seam at the horizon"
        );
    }

    #[test]
    fn the_haze_buries_the_far_edge_of_the_clipmap() {
        let stream = GeologyStreamConfig::default();
        let FogFalloff::ExponentialSquared { density } = horizon_haze(&stream).falloff else {
            panic!("a linear haze cannot follow a clipmap whose reach is a resource");
        };
        assert!(
            haze_transmittance(density, stream.radius) <= 0.1,
            "blocks vanish at {} m with only {:.0}% of the haze laid over them",
            stream.radius,
            100.0 * (1.0 - haze_transmittance(density, stream.radius))
        );
    }

    #[test]
    fn the_haze_leaves_the_ground_the_camera_flies_over_alone() {
        let stream = GeologyStreamConfig::default();
        let FogFalloff::ExponentialSquared { density } = horizon_haze(&stream).falloff else {
            panic!("a linear haze cannot follow a clipmap whose reach is a resource");
        };
        assert!(
            haze_transmittance(density, HAZE_CLEAR_METRES) >= 0.99,
            "rock at {} m reads {:.0}% washed out",
            HAZE_CLEAR_METRES,
            100.0 * (1.0 - haze_transmittance(density, HAZE_CLEAR_METRES))
        );
    }

    #[test]
    fn the_far_plane_clears_the_whole_clipmap() {
        let stream = GeologyStreamConfig::default();
        assert!(
            far_plane(&stream) >= stream.radius + BLOCK_METRES,
            "a far plane at {} m clips blocks the streamer still intends to draw",
            far_plane(&stream)
        );
    }

    #[test]
    fn the_sky_fills_the_shadows_the_sun_casts() {
        let ratio = SUN_ILLUMINANCE / SKY_AMBIENT_ILLUMINANCE;
        assert!(
            ratio <= 16.0,
            "a {ratio:.1}:1 sun to sky ratio crushes every shaded face to soot"
        );
        assert!(
            ratio >= 6.0,
            "a {ratio:.1}:1 sun to sky ratio flattens the relief into matte clay"
        );
        let sky = example_harness::lighting::SKY_AMBIENT_COLOR.to_srgba();
        assert!(
            sky.blue >= sky.red,
            "the fill stands in for the sky, so it must not be warmer than the sun"
        );
        assert!(
            example_harness::lighting::sky_ambient(SKY_AMBIENT_ILLUMINANCE).brightness > 0.0,
            "with no ambient the far side of every ridge goes black"
        );
    }

    #[test]
    fn the_far_dither_only_punctures_thick_haze() {
        let stream = GeologyStreamConfig::default();
        let density = haze_density(stream.fade_inner);
        assert!(
            haze_transmittance(density, stream.fade_inner) <= 0.5,
            "a dither starting at {} m punches holes in terrain only {:.0}% hazed",
            stream.fade_inner,
            100.0 * (1.0 - haze_transmittance(density, stream.fade_inner))
        );
    }

    #[test]
    fn the_dither_distances_arrive_as_uniforms_not_shader_constants() {
        assert!(
            !VOXEL_RENDER.contains("VOXEL_HORIZON_FADE"),
            "one demo's fog distances must not be baked into the library shader"
        );
        assert!(
            VOXEL_RENDER.contains("horizon_fade"),
            "the shader must read the fade distances out of the render uniform"
        );
    }

    #[test]
    fn pressing_f6_asks_the_streamer_to_rebuild_every_block() {
        let mut app = App::new();
        app.init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<VoxelStreamer>()
            .init_resource::<DensityHotReload>();
        let before = app.world().resource::<VoxelStreamer>().generation;
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::F6);
        let regenerate = app.world_mut().register_system(regenerate_on_demand);
        app.world_mut().run_system(regenerate).unwrap();
        assert_eq!(app.world().resource::<VoxelStreamer>().generation, before + 1);
        assert!(!app.world().resource::<DensityHotReload>().message.is_empty());
    }

}
