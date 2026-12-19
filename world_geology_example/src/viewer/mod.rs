use std::collections::HashMap;
use std::f32::consts::FRAC_PI_2;
use std::time::Duration;

use bevy::camera_controller::free_camera::{FreeCamera, FreeCameraPlugin, FreeCameraState};
use bevy::diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin};
use bevy::gizmos::gizmos::Gizmos;
use bevy::light::GlobalAmbientLight;
use bevy::pbr::wireframe::{WireframeConfig, WireframePlugin};
use bevy::pbr::{DistanceFog, FogFalloff};
use bevy::prelude::*;
use bevy::shader::Shader;
use bevy::window::PresentMode;
use bevy::winit::{UpdateMode, WinitSettings};
use bevy_shader_kit::shader_override::install_shader_override;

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

#[derive(Component)]
pub struct FlyCamera;

#[derive(Component)]
struct HudText;

#[derive(Resource, Default)]
struct DebugModes {
    wireframe: bool,
    block_bounds: bool,
    ground_collision: bool,
}

#[derive(Resource, Default)]
pub struct DensityHotReload {
    pub message: String,
}

#[derive(Resource, Default)]
struct RenderPace {
    idle_for: f32,
    uncapped: bool,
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

const MIN_SPEED: f32 = 5.0;
const MAX_SPEED: f32 = 400.0;
const RUN_RATIO: f32 = 4.0;
const SPEED_STEP: f32 = 1.25;
const LOOK_RADIANS_PER_SECOND: f32 = 1.2;
const IDLE_BEFORE_REACTIVE: f32 = 2.0;
const IDLE_WAKE: Duration = Duration::from_millis(500);
const IDLE_WAKE_BLURRED: Duration = Duration::from_secs(1);
const ACTIVE_WAKE: Duration = Duration::from_micros(16_667);
const EYE_HEIGHT: f32 = 3.0;
const GROUND_REACH: f32 = 64.0;
const PUSHED_TAG_BASE: u32 = 1024;

const TELEPORT_ANCHORS: [Vec2; 3] = [
    Vec2::new(0.0, 0.0),
    Vec2::new(-320.0, 160.0),
    Vec2::new(240.0, -480.0),
];
const OPEN_AIR_SLACK: f32 = 24.0;

pub fn open_air_y(config: &GeologyConfig) -> f32 {
    config.stream_ceiling() + OPEN_AIR_SLACK
}

pub const HORIZON_COLOR: Color = Color::srgb(0.50, 0.64, 0.82);
pub const HAZE_TRANSMITTANCE_AT_FADE: f32 = 0.15;
pub const HAZE_CLEAR_METRES: f32 = 32.0;
pub const FAR_OVER_REACH: f32 = 4.0;
pub const SUNLIGHT_DIRECTION: Vec3 = Vec3::new(0.35, -0.6, -0.25);
pub const SUN_ILLUMINANCE: f32 = 9500.0;
pub const SKY_AMBIENT_ILLUMINANCE: f32 = 1200.0;
pub const SKY_AMBIENT_COLOR: Color = Color::srgb(0.6, 0.72, 0.85);

pub fn sky_ambient() -> GlobalAmbientLight {
    GlobalAmbientLight {
        color: SKY_AMBIENT_COLOR,
        brightness: SKY_AMBIENT_ILLUMINANCE,
        ..default()
    }
}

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
        app.add_plugins((
            WireframePlugin::default(),
            FreeCameraPlugin,
            FrameTimeDiagnosticsPlugin::default(),
        ))
            .init_resource::<DebugModes>()
            .init_resource::<DensityHotReload>()
            .init_resource::<GroundProbe>()
            .init_resource::<RenderPace>()
            .init_resource::<ArenaLog>()
            .init_resource::<WinitSettings>()
            .add_systems(Startup, spawn_hud)
            .add_systems(
                Update,
                (
                    adjust_speed,
                    teleport,
                    arrow_key_look,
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
                    toggle_uncapped,
                    reload_density_shaders,
                    draw_block_bounds,
                ),
            )
            .add_systems(Update, (update_hud, log_arena, gate_rendering));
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

fn gate_rendering(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    streamer: Option<Res<VoxelStreamer>>,
    mut settings: ResMut<WinitSettings>,
    mut pace: ResMut<RenderPace>,
) {
    let streaming = match &streamer {
        Some(streamer) => streamer
            .desired
            .iter()
            .any(|key| !streamer.pool.is_finished(*key)),
        _ => true,
    };
    if streaming || keys.get_pressed().len() > 0 {
        pace.idle_for = 0.0;
    } else {
        pace.idle_for += time.delta_secs();
    }
    let idle = pace.idle_for >= IDLE_BEFORE_REACTIVE;
    settings.focused_mode = if idle {
        UpdateMode::reactive(IDLE_WAKE)
    } else {
        UpdateMode::Continuous
    };
    settings.unfocused_mode = if idle {
        UpdateMode::reactive_low_power(IDLE_WAKE_BLURRED)
    } else {
        UpdateMode::reactive_low_power(ACTIVE_WAKE)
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

fn teleport(
    keys: Res<ButtonInput<KeyCode>>,
    config: Res<GeologyConfig>,
    mut cameras: Query<&mut Transform, With<FlyCamera>>,
) {
    let targets = [
        (KeyCode::Digit1, 0),
        (KeyCode::Digit2, 1),
        (KeyCode::Digit3, 2),
    ];
    for (key, index) in targets {
        if !keys.just_pressed(key) {
            continue;
        }
        let anchor = TELEPORT_ANCHORS[index];
        for mut transform in &mut cameras {
            transform.translation = Vec3::new(anchor.x, open_air_y(&config), anchor.y);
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
) {
    if keys.just_pressed(KeyCode::F2) {
        modes.wireframe = !modes.wireframe;
        wireframe.global = modes.wireframe;
    }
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

fn shader_file(embedded: &str) -> &str {
    embedded.rsplit('/').next().unwrap_or(embedded)
}

fn shader_disk_path(embedded: &str) -> String {
    match embedded.strip_prefix(EMBEDDED_PREFIX) {
        Some(relative) => format!("{SHADER_ASSET_ROOT}/{relative}"),
        None => embedded.to_string(),
    }
}

fn read_disk_shader(embedded: &str, missing: &mut Vec<String>) -> Option<String> {
    match std::fs::read_to_string(shader_disk_path(embedded)) {
        Ok(source) => Some(source),
        Err(_) => {
            missing.push(shader_file(embedded).to_string());
            None
        }
    }
}

fn override_from_disk(
    shaders: &mut Assets<Shader>,
    embedded: &str,
    missing: &mut Vec<String>,
) -> Option<Handle<Shader>> {
    let source = read_disk_shader(embedded, missing)?;
    Some(install_shader_override(shaders, source, embedded.to_string()))
}

fn reload_in_place(
    assets: &AssetServer,
    shaders: &mut Assets<Shader>,
    embedded: &str,
    missing: &mut Vec<String>,
) {
    let Some(source) = read_disk_shader(embedded, missing) else {
        return;
    };
    let handle: Handle<Shader> = assets.load(embedded.to_string());
    let _ = shaders.insert(handle.id(), Shader::from_wesl(source, embedded.to_string()));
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
        reload_in_place(&assets, &mut shaders, embedded, &mut missing);
    }
    let landmass = override_from_disk(&mut shaders, BUILD_LANDMASS_SHADER_PATH, &mut missing);
    let columns = override_from_disk(&mut shaders, BUILD_COLUMNS_SHADER_PATH, &mut missing);
    let density = override_from_disk(&mut shaders, BUILD_DENSITIES_SHADER_PATH, &mut missing);
    let cells = override_from_disk(&mut shaders, MC_CELLS_SHADER_PATH, &mut missing);
    let prep = override_from_disk(&mut shaders, MC_PREP_INDIRECT_SHADER_PATH, &mut missing);
    let vertices = override_from_disk(&mut shaders, MC_VERTICES_SHADER_PATH, &mut missing);
    let indices = override_from_disk(&mut shaders, MC_INDICES_SHADER_PATH, &mut missing);
    let collision = override_from_disk(&mut shaders, COLLISION_SHADER_PATH, &mut missing);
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
    modes: Res<DebugModes>,
    cameras: Query<(Entity, &Transform), With<FlyCamera>>,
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
    modes: Res<DebugModes>,
    probe: Res<GroundProbe>,
    mut cameras: Query<(Entity, &mut Transform), With<FlyCamera>>,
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
    modes: Res<DebugModes>,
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

fn update_hud(
    diagnostics: Res<DiagnosticsStore>,
    streamer: Res<VoxelStreamer>,
    queue: Res<VoxelBuildQueue>,
    viewer: Res<GeologyViewer>,
    camera: Single<(Entity, &FreeCamera), With<FlyCamera>>,
    modes: Res<DebugModes>,
    reload: Res<DensityHotReload>,
    probe: Res<GroundProbe>,
    pace: Res<RenderPace>,
    mut text: Single<&mut Text, With<HudText>>,
) {
    let (entity, camera) = *camera;
    let health = queue.health();
    let fps = diagnostics
        .get(&FrameTimeDiagnosticsPlugin::FPS)
        .and_then(|d| d.smoothed())
        .unwrap_or(0.0);
    let rendered = format!(
        "fps {fps:.0}{}   speed {:.0} m/s\naltitude {:.0} m\nvoxel pool {} occupied   {} free   empty {} (hits {})\nqueued {}   dispatched {}   drawn {}   skipped {}   evictions {}\nbuild pipelines {} {}   views {}   in flight {}\narena {} meshes   verts {:.1}/{:.1} MiB   indices {:.1}/{:.1} MiB   build slots {} busy   stalled {}",
        pace_note(&pace),
        camera.walk_speed,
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
    let rendered = format!("{rendered}{}", mode_line(&modes));
    let rendered = if modes.ground_collision {
        let probed = probe
            .floor(entity)
            .map(|floor| format!("{:.0}", floor - EYE_HEIGHT))
            .unwrap_or_else(|| "out of reach".to_string());
        format!("{rendered}\nprobed ground {probed} m")
    } else {
        rendered
    };
    let rendered = if reload.message.is_empty() {
        rendered
    } else {
        format!("{rendered}\n{}", reload.message)
    };
    if text.as_str() != rendered {
        **text = Text::from(rendered);
    }
}

fn pace_note(pace: &RenderPace) -> &'static str {
    match (pace.uncapped, pace.idle_for >= IDLE_BEFORE_REACTIVE) {
        (true, true) => " uncapped idle",
        (true, false) => " uncapped",
        (false, true) => " idle",
        (false, false) => "",
    }
}

fn mode_line(modes: &DebugModes) -> String {
    let mut active: Vec<&str> = Vec::new();
    if modes.wireframe {
        active.push("wireframe");
    }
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
    fn the_embedded_leaf_names_the_disk_file() {
        assert_eq!(shader_file(DENSITY_LIBRARY_SHADER), "density.wesl");
        assert_eq!(shader_file(BUILD_DENSITIES_SHADER_PATH), "build_densities.wesl");
    }

    #[test]
    fn every_hot_reloaded_shader_lies_beside_its_embedded_copy() {
        for embedded in HOT_RELOADED {
            let path = shader_disk_path(embedded);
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
            .spawn((FlyCamera, Transform::from_xyz(10.0, 240.0, -30.0)));
        app.init_resource::<CollisionProbeQueue>()
            .init_resource::<GroundProbe>()
            .insert_resource(DebugModes {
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
        app.world_mut().spawn((FlyCamera, Transform::default()));
        app.init_resource::<CollisionProbeQueue>()
            .init_resource::<GroundProbe>()
            .init_resource::<DebugModes>();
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
            .spawn((FlyCamera, Transform::from_xyz(0.0, 5.0, 0.0)))
            .id();
        let unprobed = app
            .world_mut()
            .spawn((FlyCamera, Transform::from_xyz(0.0, 5.0, 0.0)))
            .id();
        app.init_resource::<GroundProbe>().insert_resource(DebugModes {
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
    fn pressing_a_teleport_key_moves_the_camera() {
        let config = GeologyConfig::default();
        let mut app = App::new();
        app.insert_resource(config.clone());
        app.world_mut()
            .spawn((FlyCamera, Transform::from_xyz(0.0, 5.0, 0.0)));
        app.init_resource::<ButtonInput<KeyCode>>();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Digit2);
        let warp = app.world_mut().register_system(teleport);
        app.world_mut().run_system(warp).unwrap();
        let mut placed = app.world_mut().query_filtered::<&Transform, With<FlyCamera>>();
        assert_eq!(
            placed.single(app.world()).expect("one camera").translation,
            Vec3::new(-320.0, open_air_y(&config), 160.0)
        );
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
        let sky = SKY_AMBIENT_COLOR.to_srgba();
        assert!(
            sky.blue >= sky.red,
            "the fill stands in for the sky, so it must not be warmer than the sun"
        );
        assert!(
            sky_ambient().brightness > 0.0,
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

    #[test]
    fn an_idle_viewer_stops_redrawing_itself() {
        let mut app = App::new();
        app.init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<VoxelStreamer>()
            .init_resource::<RenderPace>()
            .init_resource::<WinitSettings>()
            .init_resource::<Time>()
            .add_systems(Update, gate_rendering);
        app.update();
        assert_eq!(
            app.world().resource::<WinitSettings>().focused_mode,
            UpdateMode::Continuous,
            "a viewer that has just started must keep drawing"
        );
        for _ in 0..6 {
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(Duration::from_millis(500));
            app.update();
        }
        assert_eq!(
            app.world().resource::<WinitSettings>().focused_mode,
            UpdateMode::reactive(IDLE_WAKE),
            "an idle viewer must stop burning the gpu on identical frames"
        );
        assert_eq!(
            app.world().resource::<WinitSettings>().unfocused_mode,
            UpdateMode::reactive_low_power(IDLE_WAKE_BLURRED),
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
            UpdateMode::reactive_low_power(ACTIVE_WAKE),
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
