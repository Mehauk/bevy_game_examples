use std::collections::HashMap;
use std::f32::consts::FRAC_PI_2;

use bevy::camera_controller::free_camera::{FreeCamera, FreeCameraPlugin, FreeCameraState};
use bevy::diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin};
use bevy::gizmos::gizmos::Gizmos;
use bevy::pbr::wireframe::{WireframeConfig, WireframePlugin};
use bevy::prelude::*;
use bevy::shader::Shader;
use bevy_shader_kit::shader_override::install_shader_override;

use crate::clipmap::CLIPMAP_RENDER_SHADER_PATH;
use crate::marching_cubes::{
    BUILD_DENSITIES_SHADER_PATH, COLLISION_SHADER_PATH, CollisionProbeQueue, CollisionReply,
    CollisionRequest, FOREIGN_AO_SHADER_PATH, ForeignObject, ForeignObjectAo, MC_CELLS_SHADER_PATH,
    MC_INDICES_SHADER_PATH, MC_PREP_INDIRECT_SHADER_PATH, MC_VERTICES_SHADER_PATH, VoxelShaders,
};
use crate::streaming::GeologyViewer;
use crate::streaming::RegenerateTerrain;
use crate::streaming::clipmap::{ClipmapDebugTint, clipmap_config, min_active_level};
use crate::streaming::voxel::{VoxelOcclusionView, VoxelStreamer, VoxelTelemetry, key_aabb};
use crate::world::regions::{region_name_at, teleport_points};
use crate::{CLIPMAP_LEVELS, MacroWorld};

#[derive(Component)]
pub struct FlyCamera;

#[derive(Component)]
struct HudText;

#[derive(Component)]
struct AoBoulder;

#[derive(Resource, Default)]
struct DebugModes {
    wireframe: bool,
    block_bounds: bool,
    ground_collision: bool,
    object_ao: bool,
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

const SHADER_ASSET_ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
const EMBEDDED_PREFIX: &str = "embedded://world_geology/";
const DENSITY_LIBRARY_SHADER: &str = "embedded://world_geology/shaders/voxel/density.wesl";
const AO_LIBRARY_SHADER: &str = "embedded://world_geology/shaders/voxel/ao.wesl";
const COLLISION_LIBRARY_SHADER: &str = "embedded://world_geology/shaders/voxel/collision.wesl";

const HOT_LIBRARIES: [&str; 4] = [
    DENSITY_LIBRARY_SHADER,
    AO_LIBRARY_SHADER,
    COLLISION_LIBRARY_SHADER,
    CLIPMAP_RENDER_SHADER_PATH,
];

const MIN_SPEED: f32 = 5.0;
const MAX_SPEED: f32 = 400.0;
const RUN_RATIO: f32 = 4.0;
const SPEED_STEP: f32 = 1.25;
const LOOK_RADIANS_PER_SECOND: f32 = 1.2;
const TELEPORT_CLEARANCE: f32 = 25.0;
const EYE_HEIGHT: f32 = 3.0;
const GROUND_REACH: f32 = 64.0;
const PUSHED_TAG_BASE: u32 = 1024;
const BOULDER_RADIUS: f32 = 1.5;
const BOULDER_AHEAD: f32 = 8.0;
const BOULDER_TINT: (f32, f32, f32) = (0.78, 0.74, 0.68);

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
            .add_systems(Update, (toggle_debug_modes, reload_density_shaders, draw_block_bounds))
            .add_systems(
                Update,
                (carry_ao_boulder, shade_boulder_with_ao).chain(),
            )
            .add_systems(Update, update_hud);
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

fn teleport(
    keys: Res<ButtonInput<KeyCode>>,
    world: Res<MacroWorld>,
    mut cameras: Query<&mut Transform, With<FlyCamera>>,
) {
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
        let floor = world.ground_height(at.x, at.z) + TELEPORT_CLEARANCE;
        for mut transform in &mut cameras {
            transform.translation = at;
            transform.translation.y = at.y.max(floor);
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
    mut tint: ResMut<ClipmapDebugTint>,
    mut occlusion: ResMut<VoxelOcclusionView>,
    mut regen: ResMut<RegenerateTerrain>,
) {
    if keys.just_pressed(KeyCode::F2) {
        modes.wireframe = !modes.wireframe;
        wireframe.global = modes.wireframe;
    }
    if keys.just_pressed(KeyCode::F3) {
        modes.block_bounds = !modes.block_bounds;
    }
    if keys.just_pressed(KeyCode::F4) {
        tint.0 = !tint.0;
    }
    if keys.just_pressed(KeyCode::F5) {
        occlusion.0 = !occlusion.0;
    }
    if keys.just_pressed(KeyCode::F6) {
        regen.0 = true;
    }
    if keys.just_pressed(KeyCode::F7) {
        modes.ground_collision = !modes.ground_collision;
    }
    if keys.just_pressed(KeyCode::F8) {
        modes.object_ao = !modes.object_ao;
    }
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
    mut regen: ResMut<RegenerateTerrain>,
    mut status: ResMut<DensityHotReload>,
) {
    if !keys.just_pressed(KeyCode::F9) {
        return;
    }
    let mut missing: Vec<String> = Vec::new();
    for embedded in HOT_LIBRARIES {
        reload_in_place(&assets, &mut shaders, embedded, &mut missing);
    }
    let density = override_from_disk(&mut shaders, BUILD_DENSITIES_SHADER_PATH, &mut missing);
    let cells = override_from_disk(&mut shaders, MC_CELLS_SHADER_PATH, &mut missing);
    let prep = override_from_disk(&mut shaders, MC_PREP_INDIRECT_SHADER_PATH, &mut missing);
    let vertices = override_from_disk(&mut shaders, MC_VERTICES_SHADER_PATH, &mut missing);
    let indices = override_from_disk(&mut shaders, MC_INDICES_SHADER_PATH, &mut missing);
    let collision = override_from_disk(&mut shaders, COLLISION_SHADER_PATH, &mut missing);
    let foreign_ao = override_from_disk(&mut shaders, FOREIGN_AO_SHADER_PATH, &mut missing);
    if !missing.is_empty() {
        status.message = format!("F9 could not read {}", missing.join(", "));
        return;
    }
    let (Some(density), Some(cells), Some(prep), Some(vertices), Some(indices)) =
        (density, cells, prep, vertices, indices)
    else {
        return;
    };
    let (Some(collision), Some(foreign_ao)) = (collision, foreign_ao) else {
        return;
    };
    voxel.density = density;
    voxel.cells = cells;
    voxel.prep = prep;
    voxel.vertices = vertices;
    voxel.indices = indices;
    voxel.collision = collision;
    voxel.foreign_ao = foreign_ao;
    regen.0 = true;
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

fn boulder_colour(light: f32) -> Color {
    Color::linear_rgba(
        BOULDER_TINT.0 * light,
        BOULDER_TINT.1 * light,
        BOULDER_TINT.2 * light,
        1.0,
    )
}

fn carry_ao_boulder(
    mut commands: Commands,
    modes: Res<DebugModes>,
    cameras: Option<Single<&GlobalTransform, With<FlyCamera>>>,
    carried: Query<Entity, With<AoBoulder>>,
    mut placed: Query<&mut Transform, With<AoBoulder>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    if !modes.object_ao {
        for boulder in &carried {
            commands.entity(boulder).despawn();
        }
        return;
    }
    let Some(camera) = cameras else {
        return;
    };
    let ahead = camera.translation() + camera.forward() * BOULDER_AHEAD;
    if let Ok(mut transform) = placed.single_mut() {
        transform.translation = ahead;
        return;
    }
    commands.spawn((
        AoBoulder,
        ForeignObject::new(BOULDER_RADIUS),
        ForeignObjectAo::default(),
        Mesh3d(meshes.add(Sphere::new(BOULDER_RADIUS))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: boulder_colour(1.0),
            perceptual_roughness: 0.9,
            ..default()
        })),
        Transform::from_translation(ahead),
        GlobalTransform::from_translation(ahead),
    ));
}

fn shade_boulder_with_ao(
    boulders: Query<(&MeshMaterial3d<StandardMaterial>, &ForeignObjectAo), With<AoBoulder>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    for (handle, ao) in &boulders {
        let shaded = boulder_colour(ao.ambient());
        if let Some(mut material) = materials.get_mut(handle)
            && material.base_color != shaded
        {
            material.base_color = shaded;
        }
    }
}

fn draw_block_bounds(modes: Res<DebugModes>, streamer: Res<VoxelStreamer>, mut gizmos: Gizmos) {
    if !modes.block_bounds {
        return;
    }
    for key in &streamer.desired {
        let aabb = key_aabb(*key);
        let mut transform = Transform::from_translation(Vec3::from(aabb.center));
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

fn update_hud(
    diagnostics: Res<DiagnosticsStore>,
    telemetry: Res<VoxelTelemetry>,
    viewer: Res<GeologyViewer>,
    camera: Single<(Entity, &FreeCamera), With<FlyCamera>>,
    world: Res<MacroWorld>,
    modes: Res<DebugModes>,
    occlusion: Res<VoxelOcclusionView>,
    reload: Res<DensityHotReload>,
    probe: Res<GroundProbe>,
    boulders: Query<&ForeignObjectAo, With<AoBoulder>>,
    mut text: Single<&mut Text, With<HudText>>,
) {
    let (entity, camera) = *camera;
    let fps = diagnostics
        .get(&FrameTimeDiagnosticsPlugin::FPS)
        .and_then(|d| d.smoothed())
        .unwrap_or(0.0);
    let ground = world.ground_height(viewer.position.x, viewer.position.z);
    let height = (viewer.position.y - ground).max(1.0);
    let active = CLIPMAP_LEVELS.saturating_sub(min_active_level(height, &clipmap_config()));
    let region = region_name_at(viewer.position.x, viewer.position.z);
    let rendered = format!(
        "fps {fps:.0}   speed {:.0} m/s\nregion {region}   alt {:.0} m\nclipmap levels {active}/{CLIPMAP_LEVELS}\nvoxel pool {} occupied   {} free   empty {} (hits {})\ndrawn {}   skipped {}   evictions {}",
        camera.walk_speed,
        viewer.position.y,
        telemetry.occupied,
        telemetry.free,
        telemetry.empty_cached,
        telemetry.empty_hits,
        telemetry.drawn,
        telemetry.skipped,
        telemetry.evictions,
    );
    let rendered = format!("{rendered}{}", mode_line(&modes, occlusion.0));
    let rendered = format!("{rendered}{}", boulder_line(&modes, boulders.iter().next()));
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

fn mode_line(modes: &DebugModes, occlusion: bool) -> String {
    let mut active: Vec<&str> = Vec::new();
    if modes.wireframe {
        active.push("wireframe");
    }
    if modes.block_bounds {
        active.push("bounds");
    }
    if occlusion {
        active.push("ao");
    }
    if modes.ground_collision {
        active.push("collision");
    }
    if modes.object_ao {
        active.push("object ao");
    }
    if active.is_empty() {
        return String::new();
    }
    format!("\ndebug {}", active.join(" "))
}

fn boulder_line(modes: &DebugModes, boulder: Option<&ForeignObjectAo>) -> String {
    if !modes.object_ao {
        return String::new();
    }
    match boulder {
        Some(boulder) => format!(
            "\nboulder occlusion {:.2}   ambient {:.2}",
            boulder.occlusion,
            boulder.ambient()
        ),
        None => "\nboulder unprobed".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOT_RELOADED: [&str; 11] = [
        DENSITY_LIBRARY_SHADER,
        AO_LIBRARY_SHADER,
        COLLISION_LIBRARY_SHADER,
        CLIPMAP_RENDER_SHADER_PATH,
        BUILD_DENSITIES_SHADER_PATH,
        MC_CELLS_SHADER_PATH,
        MC_PREP_INDIRECT_SHADER_PATH,
        MC_VERTICES_SHADER_PATH,
        MC_INDICES_SHADER_PATH,
        COLLISION_SHADER_PATH,
        FOREIGN_AO_SHADER_PATH,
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
    fn pressing_f9_installs_the_disk_shaders_and_regenerates() {
        bevy::tasks::IoTaskPool::get_or_init(Default::default);
        let mut app = App::new();
        app.add_plugins(AssetPlugin::default())
            .init_asset::<Shader>()
            .init_resource::<VoxelShaders>()
            .init_resource::<RegenerateTerrain>()
            .init_resource::<DensityHotReload>()
            .init_resource::<ButtonInput<KeyCode>>();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::F9);
        let reload = app.world_mut().register_system(reload_density_shaders);
        app.world_mut().run_system(reload).unwrap();
        let world = app.world();
        assert!(world.resource::<RegenerateTerrain>().0);
        assert_eq!(
            world.resource::<DensityHotReload>().message,
            "density.wesl reloaded"
        );
        assert!(world.resource::<VoxelShaders>().density.is_uuid());
        assert!(world.resource::<VoxelShaders>().vertices.is_uuid());
    }

    use crate::marching_cubes::{PROBE_PUSH_OUT, PROBE_RAYMARCH};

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

    fn boulder_app(modes: DebugModes) -> App {
        let mut app = App::new();
        app.add_plugins(AssetPlugin::default())
            .init_asset::<Mesh>()
            .init_asset::<StandardMaterial>()
            .insert_resource(modes);
        app
    }

    fn fly_towards(app: &mut App, at: Vec3, facing: Quat) -> Entity {
        app.world_mut()
            .spawn((
                FlyCamera,
                Transform::from_translation(at).with_rotation(facing),
                GlobalTransform::from_translation(at) * GlobalTransform::from_rotation(facing),
            ))
            .id()
    }

    fn carried_boulders(world: &mut World) -> Vec<Entity> {
        world
            .query_filtered::<Entity, With<AoBoulder>>()
            .iter(world)
            .collect()
    }

    #[test]
    fn the_boulder_hovers_ahead_of_the_camera() {
        let mut app = boulder_app(DebugModes {
            object_ao: true,
            ..default()
        });
        fly_towards(&mut app, Vec3::new(0.0, 100.0, 0.0), Quat::IDENTITY);
        let carry = app.world_mut().register_system(carry_ao_boulder);
        app.world_mut().run_system(carry).unwrap();
        let boulders = carried_boulders(app.world_mut());
        assert_eq!(boulders.len(), 1);
        let world = app.world();
        assert_eq!(
            world.entity(boulders[0]).get::<Transform>().unwrap().translation,
            Vec3::new(0.0, 100.0, -BOULDER_AHEAD)
        );
        assert_eq!(
            world.entity(boulders[0]).get::<ForeignObject>().unwrap().radius,
            BOULDER_RADIUS
        );
    }

    #[test]
    fn the_boulder_follows_the_camera_without_a_second_spawn() {
        let mut app = boulder_app(DebugModes {
            object_ao: true,
            ..default()
        });
        let camera = fly_towards(&mut app, Vec3::ZERO, Quat::IDENTITY);
        let carry = app.world_mut().register_system(carry_ao_boulder);
        app.world_mut().run_system(carry).unwrap();
        let boulder = carried_boulders(app.world_mut())[0];
        *app.world_mut()
            .entity_mut(camera)
            .get_mut::<GlobalTransform>()
            .unwrap() = GlobalTransform::from_translation(Vec3::new(0.0, 40.0, 20.0));
        app.world_mut().run_system(carry).unwrap();
        let boulders = carried_boulders(app.world_mut());
        assert_eq!(boulders, vec![boulder]);
        assert_eq!(
            app.world()
                .entity(boulder)
                .get::<Transform>()
                .unwrap()
                .translation,
            Vec3::new(0.0, 40.0, 20.0 - BOULDER_AHEAD)
        );
    }

    #[test]
    fn the_boulder_walks_the_way_the_camera_looks() {
        let mut app = boulder_app(DebugModes {
            object_ao: true,
            ..default()
        });
        fly_towards(
            &mut app,
            Vec3::new(5.0, 60.0, 7.0),
            Quat::from_rotation_y(-FRAC_PI_2),
        );
        let carry = app.world_mut().register_system(carry_ao_boulder);
        app.world_mut().run_system(carry).unwrap();
        let boulders = carried_boulders(app.world_mut());
        assert_eq!(boulders.len(), 1);
        let placed = app
            .world()
            .entity(boulders[0])
            .get::<Transform>()
            .unwrap()
            .translation;
        assert!(
            placed.distance(Vec3::new(5.0 + BOULDER_AHEAD, 60.0, 7.0)) < 1e-4,
            "{placed:?}"
        );
    }

    #[test]
    fn turning_object_ao_off_despawns_the_boulder() {
        let mut app = boulder_app(DebugModes {
            object_ao: true,
            ..default()
        });
        fly_towards(&mut app, Vec3::ZERO, Quat::IDENTITY);
        let carry = app.world_mut().register_system(carry_ao_boulder);
        app.world_mut().run_system(carry).unwrap();
        assert_eq!(carried_boulders(app.world_mut()).len(), 1);
        app.world_mut().resource_mut::<DebugModes>().object_ao = false;
        app.world_mut().run_system(carry).unwrap();
        assert!(carried_boulders(app.world_mut()).is_empty());
    }

    #[test]
    fn no_camera_means_no_boulder() {
        let mut app = boulder_app(DebugModes {
            object_ao: true,
            ..default()
        });
        let carry = app.world_mut().register_system(carry_ao_boulder);
        app.world_mut().run_system(carry).unwrap();
        assert!(carried_boulders(app.world_mut()).is_empty());
    }

    #[test]
    fn an_occluded_boulder_is_shaded_darker() {
        let mut app = boulder_app(DebugModes::default());
        let material = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial::default());
        let boulder = app
            .world_mut()
            .spawn((
                AoBoulder,
                MeshMaterial3d(material.clone()),
                ForeignObjectAo::default(),
            ))
            .id();
        let shade = app.world_mut().register_system(shade_boulder_with_ao);
        app.world_mut().run_system(shade).unwrap();
        assert_eq!(
            app.world()
                .resource::<Assets<StandardMaterial>>()
                .get(&material)
                .unwrap()
                .base_color,
            boulder_colour(1.0)
        );
        app.world_mut()
            .entity_mut(boulder)
            .get_mut::<ForeignObjectAo>()
            .unwrap()
            .occlusion = 1.0;
        app.world_mut().run_system(shade).unwrap();
        assert_eq!(
            app.world()
                .resource::<Assets<StandardMaterial>>()
                .get(&material)
                .unwrap()
                .base_color,
            boulder_colour(0.0)
        );
    }

    #[test]
    fn the_hud_reports_the_boulder_only_while_object_ao_is_on() {
        let modes = DebugModes {
            object_ao: true,
            ..default()
        };
        assert!(boulder_line(&DebugModes::default(), None).is_empty());
        assert_eq!(boulder_line(&modes, None), "\nboulder unprobed");
        let line = boulder_line(&modes, Some(&ForeignObjectAo { occlusion: 0.25 }));
        assert!(line.contains("occlusion 0.25"), "{line}");
        assert!(line.contains("ambient 0.75"), "{line}");
    }
}
