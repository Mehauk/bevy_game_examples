use std::f32::consts::FRAC_PI_2;
use std::path::PathBuf;
use std::sync::Arc;

use bevy::{
    asset::{RenderAssetUsages, embedded_asset},
    camera::primitives::Aabb,
    camera_controller::free_camera::{FreeCamera, FreeCameraPlugin, FreeCameraState},
    core_pipeline::{prepass::DepthPrepass, tonemapping::Tonemapping},
    gltf::{
        GltfExtras, GltfMaterialExtras, GltfMaterialName, GltfMeshExtras, GltfMeshName,
        GltfSceneExtras, GltfSceneName,
    },
    light::{EnvironmentMapLight, GlobalAmbientLight, NotShadowCaster},
    mesh::{Indices, PrimitiveTopology},
    pbr::{ExtendedMaterial, MaterialExtension, MaterialPlugin, ScreenSpaceTransmission},
    prelude::*,
    render::render_resource::{
        AsBindGroup, Extent3d, ShaderType, TextureDimension, TextureFormat, TextureViewDescriptor,
        TextureViewDimension,
    },
    shader::ShaderRef,
    tasks::AsyncComputeTaskPool,
};
use bevy_shader_kit::{
    ShaderKitPlugin, SkyAtmosphere, SkyExt, SkyMaterial, WorldField, WorldGridSpec,
};
use bevy_splines::{
    CorridorProfile, CrossSection, ExtrudeConfig, SampledSpline, SplineChannel, SplineSpatialIndex,
    SplineSpec, extrude_corridor,
};
use world_water::bodies::bake::{
    BakedWaterField, LakeBasinShape, RiverSpline, WaterBakeSpec, bake_water_field,
    tag_river_corridor,
};
use world_water::buoyancy::{BuoyancySystems, BuoyancyWaterSamples, Buoyant};
use world_water::ripples::{RippleField, RippleSystems};
use world_water::{
    CoastalField, FftBakeReceiver, FftSwellField, OceanExclusionZone, SeaBed, SeaState, SeaViewer,
    bake_coastal_field, coastal_rebake_needed, coast_swash_baked_at,
    UnderwaterPostProcess, WaterBodies, WaterBody, WaterBodyId, WaterBodyKind,
    WaterDye, WaterKitPlugin, WaterMaterial, WaterPlugin, WaterQualityConfig, WaterQuery,
    WaterSample, WaterSurface, WaveSpectrumWeights, apply_body_material, coast_swash_at,
    scalar_field_image, sea_surface_offset, shore_vert_damp, terrain_field_image,
};

use crate::boat::{Boat, BoatPlugin, HULL_LENGTH};
use crate::rocks::{RockField, bake_rock_field, place_rocks, spawn_rock_props, wet_rock_models};

mod boat;
mod rocks;

pub const WORLD_HALF: f32 = 300.0;
pub const FIELD_CELLS: u32 = 512;
pub const COAST_CELLS: u32 = 256;
pub const TERRAIN_CELLS: u32 = 385;
pub const SEA_LEVEL: f32 = 0.0;
pub const RIVER_LEVEL: f32 = 3.0;
pub const RIVER_WIDTH: f32 = 9.0;
pub const RIVER_SPEED: f32 = 1.0;
pub const RIVER_BED_DEPTH: f32 = 0.8;
pub const RIVER_BANK_SHOULDER: f32 = 1.5;
pub const PLUNGE_POOL_FLOOR: f32 = -2.8;
pub const PLUNGE_POOL_RADIUS: f32 = 6.0;

const TERRAIN_STEP: f32 = 2.0 * WORLD_HALF / (TERRAIN_CELLS - 1) as f32;

const fn cells(count: i32) -> f32 {
    count as f32 * TERRAIN_STEP
}

pub const LAKE_CROWN: (Vec2, Vec2) = (Vec2::splat(cells(-18)), Vec2::splat(cells(18)));
pub const LAKE_TERRACE: (Vec2, Vec2) = (vec2(cells(40), cells(-10)), vec2(cells(62), cells(10)));
pub const LAKE_SHORE: (Vec2, Vec2) = (vec2(cells(-90), cells(-12)), vec2(cells(-70), cells(12)));
pub const RIVER_BOUNDS: (Vec2, Vec2) = (vec2(24.0, -122.0), vec2(144.0, -8.0));

const LAKE_CROWN_LEVEL: f32 = 10.5;
const LAKE_TERRACE_LEVEL: f32 = 5.5;
const LAKE_SHORE_LEVEL: f32 = 0.5;
const LAKE_CELLS: usize = 16;

const STILL_DYE: WaterDye = WaterDye {
    shallow: Vec3::new(0.34, 0.62, 0.46),
    deep: Vec3::new(0.04, 0.20, 0.14),
    beers_law: 0.3,
    depth_offset: 0.0,
    tint_exponent: 1.5,
    pad0: 0.0,
};

const CALM_INLAND_WAVES: WaveSpectrumWeights = WaveSpectrumWeights {
    gerstner: 0.0,
    fft: 0.0,
    fbm_amplitude: 0.2,
    fbm_frequency: 0.35,
    fbm_speed: 0.6,
    pad0: 0.0,
    pad1: 0.0,
    pad2: 0.0,
};

#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub half: f32,
    pub height: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Pit {
    pub min: Vec2,
    pub max: Vec2,
    pub floor: f32,
}

impl Pit {
    fn holds(&self, at: Vec2) -> bool {
        at.x >= self.min.x && at.x <= self.max.x && at.y >= self.min.y && at.y <= self.max.y
    }
}

#[derive(Clone, Debug)]
pub struct RiverCarve {
    pub index: SplineSpatialIndex,
    pub width: SplineChannel<f32>,
    pub depth: f32,
    pub pool: Vec4,
}

#[derive(Clone, Debug, Resource)]
pub struct Staircase {
    pub steps: Vec<Step>,
    pub pits: Vec<Pit>,
    pub river: Option<RiverCarve>,
}

impl Staircase {
    pub fn terrace() -> Self {
        Self {
            steps: vec![
                Step {
                    half: cells(192),
                    height: -9.0,
                },
                Step {
                    half: cells(154),
                    height: -3.0,
                },
                Step {
                    half: cells(92),
                    height: 2.0,
                },
                Step {
                    half: cells(64),
                    height: 7.0,
                },
                Step {
                    half: cells(28),
                    height: 12.0,
                },
            ],
            pits: vec![
                Pit {
                    min: LAKE_CROWN.0,
                    max: LAKE_CROWN.1,
                    floor: 8.0,
                },
                Pit {
                    min: LAKE_TERRACE.0,
                    max: LAKE_TERRACE.1,
                    floor: 3.0,
                },
                Pit {
                    min: LAKE_SHORE.0,
                    max: LAKE_SHORE.1,
                    floor: -2.0,
                },
            ],
            river: None,
        }
    }

    pub fn with_river(mut self, route: &SampledSpline, pool: Vec4) -> Self {
        self.river = Some(RiverCarve {
            index: SplineSpatialIndex::new(route),
            width: river_width_channel(1.0),
            depth: RIVER_BED_DEPTH,
            pool,
        });
        self
    }

    fn river_bed(&self, at: Vec2) -> f32 {
        let Some(carve) = &self.river else {
            return f32::MAX;
        };
        let hit = carve.index.closest_point_xz(at);
        let reach = carve.width.sample(hit.u) * 0.5 + RIVER_BANK_SHOULDER;
        if hit.distance_xz > reach {
            return f32::MAX;
        }
        let t = hit.distance_xz / reach;
        let bed = hit.closest_point.y - carve.depth * (1.0 - t * t);
        let rim = hit.closest_point.y;
        let pool_t = (at.distance(carve.pool.xy()) / carve.pool.w).clamp(0.0, 1.0);
        let bowl = carve.pool.z + (rim - carve.pool.z) * pool_t * pool_t;
        bed.min(bowl)
    }
}

const COAST_EDGE: f32 = cells(64);
const COAST_TOP: f32 = 7.0;
const COAST_FLOOR: f32 = -9.0;
const COAST_TAPER: f32 = 0.45;

fn smooth_unit(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

fn coast_ramp(x: f32) -> f32 {
    let t = (-x - COAST_EDGE) / (WORLD_HALF - COAST_EDGE);
    COAST_TOP - (COAST_TOP - COAST_FLOOR) * smooth_unit(t.clamp(0.0, 1.0))
}

fn coast_blend(x: f32, z: f32) -> f32 {
    if x >= -COAST_EDGE {
        return 0.0;
    }
    let ratio = z.abs() / x.abs();
    smooth_unit(((1.0 - ratio) / COAST_TAPER).clamp(0.0, 1.0))
}

impl Staircase {
    fn terrace_height(&self, x: f32, z: f32) -> f32 {
        let mut height = self.steps.first().map(|step| step.height).unwrap_or(0.0);
        for step in &self.steps {
            if x.abs() <= step.half && z.abs() <= step.half {
                height = step.height;
            }
        }
        let blend = coast_blend(x, z);
        if blend <= 0.0 {
            return height;
        }
        height + (coast_ramp(x) - height) * blend
    }
}

impl SeaBed for Staircase {
    fn ground_height(&self, x: f32, z: f32) -> f32 {
        let at = Vec2::new(x, z);
        let pit = self
            .pits
            .iter()
            .filter(|pit| pit.holds(at))
            .map(|pit| pit.floor)
            .fold(self.terrace_height(x, z), f32::min);
        pit.min(self.river_bed(at))
    }

    fn spill_height(&self, x: f32, z: f32) -> f32 {
        self.terrace_height(x, z)
    }

    fn texel(&self) -> Vec2 {
        Vec2::splat(2.0 * WORLD_HALF / FIELD_CELLS as f32)
    }
}

#[derive(Resource)]
pub struct RiverRoute(pub SampledSpline);

pub fn river_knots() -> Vec<Vec3> {
    [
        (30.0, -15.0, 10.6),
        (50.0, -27.0, 9.8),
        (72.0, -46.0, 7.3),
        (97.0, -67.0, 7.3),
        (102.0, -71.0, 2.1),
        (110.0, -77.0, 1.9),
        (130.0, -95.0, 1.0),
        (152.0, -115.0, 0.0),
    ]
    .into_iter()
    .map(|(x, z, y)| Vec3::new(x, y, z))
    .collect()
}

pub fn river_plunge() -> Vec4 {
    let foot = river_knots()[4];
    vec4(foot.x, foot.z, PLUNGE_POOL_FLOOR, PLUNGE_POOL_RADIUS)
}

pub fn river_width_channel(scale: f32) -> SplineChannel<f32> {
    SplineChannel::new(
        [
            (0.0, 9.0),
            (0.5, 9.0),
            (0.58, 15.0),
            (0.66, 9.0),
            (1.0, 11.0),
        ]
        .map(|(u, width)| (u, width * scale)),
    )
}

pub fn demo_bodies() -> WaterBodies {
    let mut bodies = WaterBodies::default();

    let mut ocean = WaterBody::new(WaterBodyId::OCEAN, WaterBodyKind::Ocean, "Ocean");
    ocean.base_level = SEA_LEVEL;
    ocean.bounds = (Vec2::splat(-WORLD_HALF), Vec2::splat(WORLD_HALF));
    ocean.exclusion_zones = vec![
        OceanExclusionZone::rect(LAKE_CROWN.0, LAKE_CROWN.1),
        OceanExclusionZone::rect(LAKE_TERRACE.0, LAKE_TERRACE.1),
        OceanExclusionZone::rect(LAKE_SHORE.0, LAKE_SHORE.1),
        OceanExclusionZone::rect(RIVER_BOUNDS.0, RIVER_BOUNDS.1),
    ];
    bodies.insert(ocean);

    for (id, name, bounds, level) in [
        (WaterBodyId(1), "Lake Crown", LAKE_CROWN, LAKE_CROWN_LEVEL),
        (
            WaterBodyId(2),
            "Lake Terrace",
            LAKE_TERRACE,
            LAKE_TERRACE_LEVEL,
        ),
        (WaterBodyId(3), "Lake Shore", LAKE_SHORE, LAKE_SHORE_LEVEL),
    ] {
        let mut lake = WaterBody::new(id, WaterBodyKind::LakeBasin, name);
        lake.base_level = level;
        lake.bounds = bounds;
        lake.material.dye = STILL_DYE;
        lake.material.waves = CALM_INLAND_WAVES;
        bodies.insert(lake);
    }

    let mut river = WaterBody::new(WaterBodyId(4), WaterBodyKind::RiverSpline, "Terrace River");
    river.base_level = RIVER_LEVEL;
    river.bounds = RIVER_BOUNDS;
    river.material.waves = CALM_INLAND_WAVES;
    river.material.dye = WaterDye {
        shallow: Vec3::new(0.42, 0.72, 0.66),
        deep: Vec3::new(0.05, 0.24, 0.30),
        ..STILL_DYE
    };
    bodies.insert(river);

    bodies
}

fn lake_polygon(bounds: (Vec2, Vec2)) -> Vec<Vec2> {
    let (min, max) = bounds;
    vec![
        vec2(min.x, min.y),
        vec2(max.x, min.y),
        vec2(max.x, max.y),
        vec2(min.x, max.y),
    ]
}

fn bake_shapes() -> (Vec<RiverSpline>, Vec<LakeBasinShape>) {
    let spec = SplineSpec::new(river_knots());
    let river = RiverSpline::new(
        WaterBodyId(4),
        spec,
        river_width_channel(1.0),
        SplineChannel::constant(RIVER_SPEED),
    )
    .enforce_downward();
    let lakes: Vec<LakeBasinShape> = [
        (WaterBodyId(1), LAKE_CROWN, LAKE_CROWN_LEVEL),
        (WaterBodyId(2), LAKE_TERRACE, LAKE_TERRACE_LEVEL),
        (WaterBodyId(3), LAKE_SHORE, LAKE_SHORE_LEVEL),
    ]
    .into_iter()
    .map(|(id, bounds, level)| LakeBasinShape {
        body: id,
        polygon: lake_polygon(bounds),
        level,
    })
    .collect();
    (vec![river], lakes)
}

#[derive(Resource)]
pub struct DemoField {
    pub resolution: UVec2,
    pub bounds_min: Vec2,
    pub size: Vec2,
    pub heights: Vec<f32>,
    pub spill: Vec<f32>,
    pub depths: Vec<f32>,
    pub surface: Arc<Vec<f32>>,
    pub flow: Arc<Vec<Vec2>>,
    pub water_depths: Arc<Vec<f32>>,
    pub body_ids: Arc<Vec<WaterBodyId>>,
}

trait Corner: Copy {
    fn mixed(self, other: Self, t: f32) -> Self;

    fn dry(self) -> bool;
}

impl Corner for f32 {
    fn mixed(self, other: Self, t: f32) -> Self {
        self.lerp(other, t)
    }

    fn dry(self) -> bool {
        !self.is_finite()
    }
}

impl Corner for Vec2 {
    fn mixed(self, other: Self, t: f32) -> Self {
        self.lerp(other, t)
    }

    fn dry(self) -> bool {
        !self.is_finite()
    }
}

fn blend_corners<T: Corner>(
    spec: &WorldGridSpec,
    values: &[T],
    at: Vec2,
    slot: usize,
) -> Option<T> {
    let still = values[slot];
    if still.dry() {
        return None;
    }
    let pos = spec.corner_pos(at.x, at.y);
    let weight = pos - pos.floor();
    let last = spec.resolution - UVec2::splat(1);
    let column = pos.x as usize;
    let row = pos.y as usize;
    let east = (column + 1).min(last.x as usize);
    let north = (row + 1).min(last.y as usize);
    let stride = spec.resolution.x as usize;
    let corner = |column: usize, row: usize| {
        let value = values[row * stride + column];
        if value.dry() {
            still
        } else {
            value
        }
    };
    let near = corner(column, row).mixed(corner(east, row), weight.x);
    let far = corner(column, north).mixed(corner(east, north), weight.x);
    Some(near.mixed(far, weight.y))
}

impl DemoField {
    pub fn bake(bed: &Staircase, bodies: &WaterBodies) -> (Self, BakedWaterField) {
        let resolution = UVec2::splat(FIELD_CELLS);
        let size = Vec2::splat(2.0 * WORLD_HALF);
        let bounds_min = Vec2::splat(-WORLD_HALF);
        let texel = size / resolution.as_vec2();
        let count = resolution.x as usize * resolution.y as usize;
        let (rivers, lakes) = bake_shapes();
        let baked = bake_water_field(
            WaterBakeSpec::new(bounds_min, bounds_min + size, FIELD_CELLS),
            &rivers,
            &lakes,
        );
        let ocean = bodies
            .iter()
            .find(|body| body.kind == WaterBodyKind::Ocean)
            .expect("the demo sea is an ocean body");
        let mut heights = Vec::with_capacity(count);
        let mut spill = Vec::with_capacity(count);
        let mut depths = Vec::with_capacity(count);
        let mut surface = Vec::with_capacity(count);
        let mut flow = Vec::with_capacity(count);
        let mut water_depths = Vec::with_capacity(count);
        let mut body_ids = Vec::with_capacity(count);
        for j in 0..resolution.y {
            for i in 0..resolution.x {
                let at = bounds_min + (Vec2::new(i as f32, j as f32) + Vec2::splat(0.5)) * texel;
                let ground = bed.ground_height(at.x, at.y);
                let slot = baked.index(i, j);
                let sea = ocean.covers(at) && !ocean.is_excluded(at);
                let depth = if sea {
                    (ocean.base_level - ground).max(0.0)
                } else {
                    0.0
                };
                let level = if baked.material_id[slot] != 0 {
                    baked.height[slot]
                } else if depth > 0.0 {
                    ground + depth
                } else {
                    f32::NAN
                };
                heights.push(ground);
                spill.push(bed.spill_height(at.x, at.y));
                depths.push(depth);
                surface.push(level);
                flow.push(baked.flow[slot]);
                water_depths.push(if level.is_finite() {
                    (level - ground).max(0.0)
                } else {
                    0.0
                });
                body_ids.push(
                    bodies
                        .body_at(at)
                        .map(|body| body.id)
                        .unwrap_or(WaterBodyId::OCEAN),
                );
            }
        }
        (
            Self {
                resolution,
                bounds_min,
                size,
                heights,
                spill,
                depths,
                surface: Arc::new(surface),
                flow: Arc::new(flow),
                water_depths: Arc::new(water_depths),
                body_ids: Arc::new(body_ids),
            },
            baked,
        )
    }

    pub fn world_field(&self) -> WorldField {
        WorldField {
            bounds_min: self.bounds_min,
            inv_size: Vec2::splat(1.0) / self.size,
        }
    }

    fn cell_of(&self, x: f32, z: f32) -> Option<usize> {
        let cell = (Vec2::new(x, z) - self.bounds_min) * self.resolution.as_vec2() / self.size;
        let column = cell.x.floor() as i32;
        let row = cell.y.floor() as i32;
        if column < 0
            || row < 0
            || column >= self.resolution.x as i32
            || row >= self.resolution.y as i32
        {
            return None;
        }
        Some(row as usize * self.resolution.x as usize + column as usize)
    }

    pub fn surface_at(&self, x: f32, z: f32) -> Option<f32> {
        let level = self.surface.get(self.cell_of(x, z)?).copied()?;
        if level.is_finite() { Some(level) } else { None }
    }

    pub fn flow_at(&self, x: f32, z: f32) -> Vec2 {
        self.flow
            .get(self.cell_of(x, z).unwrap_or(0))
            .copied()
            .unwrap_or(Vec2::ZERO)
    }

    pub fn water_query<B: SeaBed + Send + Sync + 'static>(
        &self,
        sea: &SeaState,
        bed: B,
        baked: &BakedSwell,
        coastal: Option<&CoastalField>,
        time: f32,
    ) -> WaterQuery {
        let surface = self.surface.clone();
        let flow = self.flow.clone();
        let depths = self.water_depths.clone();
        let body_ids = self.body_ids.clone();
        let resolution = self.resolution;
        let bounds_min = self.bounds_min;
        let size = self.size;
        let tide = sea.sea_level - sea.base_level;
        let sea_level = sea.sea_level;
        let swells = sea.effective_swells();
        let (swell_gain, chop_gain) = sea.effective_fft_strengths();
        let baked_swell = baked.swell.clone();
        let baked_chop = baked.chop.clone();
        let use_fft = sea.fft_enabled && sea.swells_enabled && baked.swell.is_some();
        let coast = sea.coast_uniform();
        let coast_on = sea.coast_enabled;
        let swash_on = coast_on && sea.swells_enabled;
        let shore = coastal.cloned();
        let spec = WorldGridSpec::new(resolution, bounds_min, size);
        let swell_at = move |at: Vec2| -> f32 {
            if !use_fft {
                return swells.height_at(at.x, at.y, time, 0.0);
            }
            let mut height = baked_swell
                .as_deref()
                .map_or(0.0, |field| field.height_at(at.x, at.y, time, swell_gain));
            if let Some(chop) = baked_chop.as_deref() {
                height += chop.height_at(at.x, at.y, time, chop_gain);
            }
            height
        };
        let crest_at = move |at: Vec2, open_sea: bool| -> f32 {
            let rest = sea_level - bed.ground_height(at.x, at.y);
            let damp = if !open_sea {
                0.0
            } else if coast_on {
                coast.vert_damp(rest)
            } else {
                shore_vert_damp(rest)
            };
            let swash = if open_sea && swash_on {
                match &shore {
                    Some(field) => {
                        coast_swash_baked_at(field, &bed, sea_level, &coast, at.x, at.y, time)
                    }
                    None => coast_swash_at(&bed, sea_level, &coast, at.x, at.y, time),
                }
            } else {
                0.0
            };
            sea_surface_offset(swell_at(at) * damp, swash, rest)
        };
        let mut query = WaterQuery::new();
        query.push(move |at| {
            let cell = (at - bounds_min) * resolution.as_vec2() / size;
            let column = cell.x.floor() as i32;
            let row = cell.y.floor() as i32;
            if column < 0 || row < 0 || column >= resolution.x as i32 || row >= resolution.y as i32
            {
                return None;
            }
            let slot = row as usize * resolution.x as usize + column as usize;
            let level = blend_corners(&spec, surface.as_slice(), at, slot)?;
            let body = body_ids[slot];
            let open_sea = body == WaterBodyId::OCEAN;
            let drift = blend_corners(&spec, flow.as_slice(), at, slot).unwrap_or(Vec2::ZERO);
            let rest = blend_corners(&spec, depths.as_slice(), at, slot).unwrap_or(depths[slot]);
            let crest = crest_at(at, open_sea);
            let step = 0.5;
            let east = crest_at(at + Vec2::X * step, open_sea);
            let north = crest_at(at + Vec2::Y * step, open_sea);
            Some(WaterSample {
                surface: level + tide + crest,
                normal: vec3((crest - east) / step, 1.0, (crest - north) / step).normalize(),
                velocity: vec3(drift.x, 0.0, drift.y),
                depth: rest,
                body,
            })
        });
        query
    }
}

#[derive(Default)]
pub struct BakedSwell {
    swell: Option<Arc<FftSwellField>>,
    chop: Option<Arc<FftSwellField>>,
    baking: bool,
}

impl BakedSwell {
    fn carry(&mut self, sea: &SeaState, baking: bool) {
        if self.swell.is_none() || baking || self.baking {
            self.swell = sea.fft_swell.clone().map(Arc::new);
            self.chop = sea.fft_chop.clone().map(Arc::new);
        }
        self.baking = baking;
    }
}

#[derive(Component)]
pub struct DemoCamera;

#[derive(Component)]
pub struct BodySurface {
    pub id: WaterBodyId,
    pub level: f32,
    pub flow: Vec2,
}

pub struct DemoPlugin;

fn demo_sea() -> SeaState {
    SeaState {
        base_level: SEA_LEVEL,
        sea_level: SEA_LEVEL,
        ..default()
    }
}

impl Plugin for DemoPlugin {
    fn build(&self, app: &mut App) {
        let route = SampledSpline::from_spec(&SplineSpec::new(river_knots()))
            .expect("the river spline has enough knots to compile");
        let staircase = Staircase::terrace().with_river(&route, river_plunge());
        let bodies = demo_bodies();
        let (field, baked) = DemoField::bake(&staircase, &bodies);
        let sea = demo_sea();
        let coastal = bake_coastal_field(
            &staircase,
            sea.sea_level,
            sea.coast_uniform().swell_dir,
            WorldGridSpec::new(
                UVec2::splat(COAST_CELLS),
                Vec2::splat(-WORLD_HALF),
                Vec2::splat(2.0 * WORLD_HALF),
            ),
        );
        let river = RiverRoute(route);
        let rocks = place_rocks(&staircase, &river);
        let obstacles = bake_rock_field(&rocks);
        app.insert_resource(sea)
            .insert_resource(staircase)
            .insert_resource(bodies)
            .insert_resource(field)
            .insert_resource(baked)
            .insert_resource(coastal)
            .insert_resource(river)
            .insert_resource(RockField(rocks))
            .insert_resource(obstacles)
            .insert_resource(DemoWaterQuery::default())
            .init_resource::<SkyIbIBake>()
            .add_systems(Startup, (spawn_terrain, spawn_rock_props))
            .add_systems(PreUpdate, spawn_body_surfaces)
            .add_systems(
                Update,
                (
                    rebuild_demo_water_query,
                    upload_fields,
                    rebake_coastal_on_tide,
                    sync_terrain_wetness,
                    wet_rock_models,
                    sync_body_surfaces,
                    sync_sky_sun,
                    drive_viewer,
                    drive_underwater_post,
                    arrow_key_look,
                )
                    .chain(),
            )
            .add_observer(rig_bow_wakes)
            .add_systems(Update, trail_bow_ripples.in_set(RippleSystems::Emit))
            .add_systems(
                FixedUpdate,
                sample_demo_water.in_set(BuoyancySystems::Sample),
            );
    }
}

const SKY_SUN_GLOW_PER_LUX: f32 = 1.0 / 10000.0;
const SKY_IBL_PER_LUX: f32 = 700.0 / 10000.0;
const SKY_IBL_FACE_TEXELS: u32 = 128;
const SKY_IBL_DIRECTION_STEPS: f32 = 64.0;
const SKY_GRADIENT_POWER: f32 = 0.45;
const SKY_SUN_POWER: f32 = 12.0;
const DEMO_SUN_ILLUMINANCE: f32 = 10000.0;

#[derive(Clone, Copy, Default, PartialEq)]
struct SkySample {
    zenith: Vec3,
    horizon: Vec3,
    sun_direction: Vec3,
    sun_glow: Vec3,
}

impl SkySample {
    fn of(sky: &SkyAtmosphere) -> Self {
        Self {
            zenith: sky.zenith,
            horizon: sky.horizon,
            sun_direction: snapped(sky.sun_direction),
            sun_glow: sky.sun_glow,
        }
    }

    fn radiance(&self, direction: Vec3) -> Vec3 {
        let gradient = direction.y.clamp(0.0, 1.0).powf(SKY_GRADIENT_POWER);
        let glow = direction.dot(self.sun_direction).max(0.0).powf(SKY_SUN_POWER);
        self.horizon.lerp(self.zenith, gradient) + self.sun_glow * glow
    }
}

#[derive(Resource, Default, PartialEq)]
struct SkyIbIBake {
    sample: SkySample,
    intensity: f32,
}

fn snapped(direction: Vec3) -> Vec3 {
    (direction * SKY_IBL_DIRECTION_STEPS)
        .round()
        .normalize_or_zero()
}

fn cubemap_face_basis(face: usize) -> (Vec3, Vec3, Vec3) {
    match face {
        0 => (Vec3::X, -Vec3::Z, -Vec3::Y),
        1 => (-Vec3::X, Vec3::Z, -Vec3::Y),
        2 => (Vec3::Y, Vec3::X, Vec3::Z),
        3 => (-Vec3::Y, Vec3::X, -Vec3::Z),
        4 => (Vec3::Z, Vec3::X, -Vec3::Y),
        _ => (-Vec3::Z, -Vec3::X, -Vec3::Y),
    }
}

fn sky_cubemap_mip_count() -> u32 {
    32 - SKY_IBL_FACE_TEXELS.leading_zeros()
}

fn sky_face_radiance(sample: &SkySample, side: u32, face: usize) -> Vec<Vec3> {
    let (centre, right, up) = cubemap_face_basis(face);
    (0..side)
        .flat_map(|row| {
            (0..side).map(move |column| {
                let s = 2.0 * (column as f32 + 0.5) / side as f32 - 1.0;
                let t = 2.0 * (row as f32 + 0.5) / side as f32 - 1.0;
                sample.radiance((centre + right * s + up * t).normalize())
            })
        })
        .collect()
}

fn halve_face(face: &[Vec3]) -> Vec<Vec3> {
    let side = (face.len() as f32).sqrt() as u32;
    if side < 2 {
        return face.to_vec();
    }
    let side = side / 2;
    let mut blurred = Vec::with_capacity((side * side) as usize);
    for row in 0..side {
        for column in 0..side {
            let at = |row: u32, column: u32| face[(row * side * 2 + column) as usize];
            let block = at(row * 2, column * 2)
                + at(row * 2, column * 2 + 1)
                + at(row * 2 + 1, column * 2)
                + at(row * 2 + 1, column * 2 + 1);
            blurred.push(block * 0.25);
        }
    }
    blurred
}

fn sky_cubemap(sample: &SkySample) -> Image {
    let side = SKY_IBL_FACE_TEXELS;
    let mip_count = sky_cubemap_mip_count();
    let mut faces: Vec<Vec<Vec3>> = (0..6)
        .map(|face| sky_face_radiance(sample, side, face))
        .collect();
    let mut data = Vec::with_capacity(6 * (side * side) as usize * 8);
    for face in 0..6 {
        for _ in 0..mip_count {
            for radiance in &faces[face] {
                for channel in [radiance.x, radiance.y, radiance.z, 1.0] {
                    data.extend_from_slice(&half::f16::from_f32(channel).to_le_bytes());
                }
            }
            faces[face] = halve_face(&faces[face]);
        }
    }
    let mut image = Image::new_uninit(
        Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: 6,
        },
        TextureDimension::D2,
        TextureFormat::Rgba16Float,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.data = Some(data);
    image.texture_descriptor.mip_level_count = mip_count;
    image.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        mip_level_count: Some(mip_count),
        ..default()
    });
    image
}

fn sync_sky_sun(
    lights: Query<(&DirectionalLight, &Transform)>,
    sky_handles: Query<&MeshMaterial3d<SkyMaterial>>,
    mut sky_materials: ResMut<Assets<SkyMaterial>>,
    mut ibls: Query<&mut EnvironmentMapLight>,
    mut images: ResMut<Assets<Image>>,
    mut bake: ResMut<SkyIbIBake>,
) {
    let Some((light, transform)) = lights.iter().next() else {
        return;
    };
    let Some(handle) = sky_handles.iter().next() else {
        return;
    };
    let Some(mut material) = sky_materials.get_mut(handle.id()) else {
        return;
    };
    let direction = -*transform.forward();
    let glow = light.color.to_linear().to_vec3() * (light.illuminance * SKY_SUN_GLOW_PER_LUX);
    let atmosphere = &mut material.extension.atmosphere;
    if atmosphere.sun_direction != direction {
        atmosphere.sun_direction = direction;
    }
    if atmosphere.sun_glow != glow {
        atmosphere.sun_glow = glow;
    }

    let target = SkyIbIBake {
        sample: SkySample::of(atmosphere),
        intensity: light.illuminance * SKY_IBL_PER_LUX,
    };
    if *bake == target {
        return;
    }
    let Some(mut ibl) = ibls.iter_mut().next() else {
        return;
    };
    if let Some(mut image) = images.get_mut(ibl.specular_map.id()) {
        *image = sky_cubemap(&target.sample);
    }
    ibl.intensity = target.intensity;
    *bake = target;
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Reflect, ShaderType)]
pub struct TerrainWetParams {
    pub water_height: f32,
    pub wetness_height: f32,
}

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
pub struct TerrainWetExt {
    #[uniform(114)]
    pub terrain_field: WorldField,
    #[texture(115, sample_type = "float", filterable = false)]
    pub terrain_height: Handle<Image>,
    #[uniform(117)]
    pub flood_field: WorldField,
    #[texture(116, sample_type = "float", filterable = false)]
    pub flood_depth: Handle<Image>,
    #[uniform(121)]
    pub wet: TerrainWetParams,
}

impl Default for TerrainWetExt {
    fn default() -> Self {
        Self {
            terrain_field: default(),
            terrain_height: default(),
            flood_field: default(),
            flood_depth: default(),
            wet: TerrainWetParams {
                water_height: f32::MIN,
                wetness_height: f32::MIN,
            },
        }
    }
}

impl MaterialExtension for TerrainWetExt {
    fn fragment_shader() -> ShaderRef {
        "embedded://world_water_example/shaders/wet_sand.wesl".into()
    }
}

pub type TerrainWetMaterial = ExtendedMaterial<StandardMaterial, TerrainWetExt>;

fn spawn_terrain(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<TerrainWetMaterial>>,
    staircase: Res<Staircase>,
    field: Res<DemoField>,
) {
    let world = field.world_field();
    commands.spawn((
        Name::new("Staircase"),
        Mesh3d(meshes.add(heightfield_mesh(
            &staircase,
            TERRAIN_CELLS,
            field.bounds_min,
            field.size,
        ))),
        MeshMaterial3d(materials.add(TerrainWetMaterial {
            base: StandardMaterial {
                base_color: Color::srgb(0.44, 0.46, 0.38),
                perceptual_roughness: 0.92,
                reflectance: 0.35,
                ..default()
            },
            extension: TerrainWetExt {
                terrain_field: world,
                flood_field: world,
                ..default()
            },
        })),
    ));
}

fn sync_terrain_wetness(
    sea: Res<SeaState>,
    handles: Query<&MeshMaterial3d<TerrainWetMaterial>>,
    mut materials: ResMut<Assets<TerrainWetMaterial>>,
) {
    let wet = TerrainWetParams {
        water_height: sea.sea_level,
        wetness_height: sea.wetness_height,
    };
    for handle in &handles {
        let Some(mut material) = materials.get_mut(&handle.0) else {
            continue;
        };
        if material.extension.wet != wet {
            material.extension.wet = wet;
        }
    }
}

fn spawn_body_surfaces(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut water: ResMut<Assets<WaterMaterial>>,
    bodies: Res<WaterBodies>,
    field: Res<DemoField>,
    baked: Res<BakedWaterField>,
    route: Res<RiverRoute>,
    surface: Option<Res<WaterSurface>>,
    mut spawned: Local<bool>,
) {
    if *spawned {
        return;
    }
    let Some(surface) = surface else {
        return;
    };
    let Some(seed) = water.get(&surface.material).cloned() else {
        return;
    };
    *spawned = true;
    for body in bodies.iter() {
        let mesh = match body.kind {
            WaterBodyKind::Ocean => continue,
            WaterBodyKind::RiverSpline => {
                let profile = CorridorProfile {
                    half_width: river_width_channel(0.5),
                    ..CorridorProfile::uniform(RIVER_WIDTH * 0.5, 0.0, 1.0)
                };
                let mut mesh = extrude_corridor(
                    &route.0,
                    &profile,
                    &CrossSection::ribbon(LAKE_CELLS),
                    &ExtrudeConfig {
                        uv_length: 1.0,
                        ..default()
                    },
                    None,
                );
                tag_river_corridor(&mut mesh, &baked);
                mesh
            }
            WaterBodyKind::LakeBasin | WaterBodyKind::CustomMesh => {
                grid_quad(body.bounds, body.base_level, LAKE_CELLS)
            }
        };
        let flow = match body.kind {
            WaterBodyKind::RiverSpline => {
                let mid = route
                    .0
                    .position_at_distance(route.0.total_length() * 0.5)
                    .xz();
                field.flow_at(mid.x, mid.y)
            }
            _ => Vec2::ZERO,
        };
        commands.spawn((
            Name::new(format!("{} Surface", body.name)),
            BodySurface {
                id: body.id,
                level: body.base_level,
                flow,
            },
            Mesh3d(meshes.add(mesh)),
            MeshMaterial3d(water.add(seed.clone())),
            NotShadowCaster,
        ));
    }
}

fn upload_fields(
    field: Res<DemoField>,
    coastal: Option<Res<CoastalField>>,
    sea: Res<SeaState>,
    surface: Option<Res<WaterSurface>>,
    mut water: ResMut<Assets<WaterMaterial>>,
    shore: Query<&MeshMaterial3d<TerrainWetMaterial>>,
    mut terrain_materials: ResMut<Assets<TerrainWetMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut uploaded: Local<bool>,
) {
    if *uploaded {
        return;
    }
    let Some(surface) = surface else {
        return;
    };
    let world = field.world_field();
    let terrain = images.add(terrain_field_image(
        field.resolution,
        &field.heights,
        &field.spill,
    ));
    let flood = images.add(scalar_field_image(field.resolution, &field.depths));
    let baked_shore = match &coastal {
        Some(field) => Some((field.world_field(), images.add(field.map_image()))),
        None => None,
    };
    let mut coast_settings = sea.coast_uniform();
    coast_settings.baked = f32::from(baked_shore.is_some());
    for handle in surface.all() {
        let Some(mut material) = water.get_mut(handle) else {
            continue;
        };
        material.extension.terrain_field = world;
        material.extension.terrain_height = terrain.clone();
        material.extension.flood_field = world;
        material.extension.flood_depth = flood.clone();
        material.extension.coast_settings = coast_settings;
        if let Some((shore_field, ref shore_map)) = baked_shore {
            material.extension.coastal_field = shore_field;
            material.extension.coastal_map = shore_map.clone();
        }
    }
    for handle in &shore {
        let Some(mut material) = terrain_materials.get_mut(&handle.0) else {
            continue;
        };
        material.extension.terrain_field = world;
        material.extension.terrain_height = terrain.clone();
        material.extension.flood_field = world;
        material.extension.flood_depth = flood.clone();
    }
    *uploaded = true;
}

fn rebake_coastal_on_tide(
    sea: Res<SeaState>,
    staircase: Res<Staircase>,
    mut coastal: ResMut<CoastalField>,
    surface: Option<Res<WaterSurface>>,
    mut water: ResMut<Assets<WaterMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut pending: Local<Option<std::sync::mpsc::Receiver<CoastalField>>>,
) {
    if let Some(rx) = pending.as_ref() {
        match rx.try_recv() {
            Ok(fresh) => {
                let map = images.add(fresh.map_image());
                let world = fresh.world_field();
                *coastal = fresh;
                let mut coast_settings = sea.coast_uniform();
                coast_settings.baked = 1.0;
                if let Some(surface) = &surface {
                    for handle in surface.all() {
                        let Some(mut material) = water.get_mut(handle) else {
                            continue;
                        };
                        material.extension.coast_settings = coast_settings;
                        material.extension.coastal_field = world;
                        material.extension.coastal_map = map.clone();
                    }
                }
                *pending = None;
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(std::sync::mpsc::TryRecvError::Disconnected) => *pending = None,
        }
        return;
    }
    let swell = sea.coast_uniform().swell_dir;
    if !coastal_rebake_needed(&coastal, sea.sea_level, swell) {
        return;
    }
    let bed = staircase.clone();
    let level = sea.sea_level;
    let spec = coastal.0.spec;
    let (tx, rx) = std::sync::mpsc::channel();
    let _task = AsyncComputeTaskPool::get()
        .spawn(async move {
            let _ = tx.send(bake_coastal_field(&bed, level, swell, spec));
        });
    *pending = Some(rx);
}

fn sync_body_surfaces(
    surface: Option<Res<WaterSurface>>,
    sea: Res<SeaState>,
    bodies: Res<WaterBodies>,
    mut water: ResMut<Assets<WaterMaterial>>,
    mut hulls: Query<(&mut BodySurface, &MeshMaterial3d<WaterMaterial>)>,
) {
    let Some(surface) = surface else {
        return;
    };
    let Some(twin) = water.get(&surface.material).cloned() else {
        return;
    };
    let tide = sea.sea_level - sea.base_level;
    for (mut body, handle) in &mut hulls {
        let Some(data) = bodies.get(body.id) else {
            continue;
        };
        let Some(mut material) = water.get_mut(&handle.0) else {
            continue;
        };
        *material = twin.clone();
        material.extension.params.ocean_body = 0.0;
        if data.kind == WaterBodyKind::RiverSpline {
            material.extension.params.body_follows_mesh = 1.0;
            material.extension.params.chute_waves = 0.06;
        }
        apply_body_material(&mut material, &data.material, body.flow);
        let level = data.base_level + tide;
        material.extension.params.water_height = level;
        body.level = level;
    }
}

#[derive(Resource, Default)]
pub struct DemoWaterQuery {
    query: WaterQuery,
    fft_live: bool,
}

fn rebuild_demo_water_query(
    time: Res<Time>,
    sea: Res<SeaState>,
    field: Res<DemoField>,
    staircase: Res<Staircase>,
    coastal: Option<Res<CoastalField>>,
    bake: Option<Res<FftBakeReceiver>>,
    mut baked: Local<BakedSwell>,
    mut shared: ResMut<DemoWaterQuery>,
) {
    baked.carry(&sea, bake.is_some());
    shared.fft_live = baked.swell.is_some();
    shared.query = field.water_query(
        &sea,
        (*staircase).clone(),
        &baked,
        coastal.as_deref(),
        time.elapsed_secs(),
    );
}

fn sample_demo_water(
    shared: Res<DemoWaterQuery>,
    mut hulls: Query<(&Buoyant, &mut BuoyancyWaterSamples, &Transform)>,
) {
    for (buoyant, mut samples, transform) in &mut hulls {
        if !buoyant.enabled {
            continue;
        }
        shared.query.sample_probes(
            buoyant,
            transform.translation,
            transform.rotation,
            &mut samples,
        );
    }
}

const BOW_RIPPLE_SPACING: f32 = 3.0;
const BOW_RIPPLE_RADIUS: f32 = 2.5;
const BOW_RIPPLE_STRENGTH_PER_METRE: f32 = 0.02;
const BOW_OFFSET: Vec3 = Vec3::new(0.0, 0.0, HULL_LENGTH * 0.5);

#[derive(Component, Default)]
pub struct BowWake {
    pub last: Option<Vec3>,
    pub travelled: f32,
    pub seconds: f32,
}

fn rig_bow_wakes(trigger: On<Add<Boat>>, mut commands: Commands) {
    commands.entity(trigger.entity).insert(BowWake::default());
}

fn trail_bow_ripples(
    time: Res<Time>,
    mut hulls: Query<(&Transform, &mut BowWake)>,
    mut ripples: ResMut<RippleField>,
) {
    let dt = time.delta_secs();
    for (transform, mut wake) in &mut hulls {
        let bow = transform.transform_point(BOW_OFFSET);
        let Some(last) = wake.last else {
            wake.last = Some(bow);
            continue;
        };
        wake.last = Some(bow);
        wake.travelled += last.distance(bow);
        wake.seconds += dt;
        if wake.travelled < BOW_RIPPLE_SPACING || wake.seconds <= 0.0 {
            continue;
        }
        let strength = wake.travelled / wake.seconds * BOW_RIPPLE_STRENGTH_PER_METRE;
        ripples.splash(bow, strength, BOW_RIPPLE_RADIUS);
        wake.travelled = 0.0;
        wake.seconds = 0.0;
    }
}

fn drive_viewer(cameras: Query<&GlobalTransform, With<DemoCamera>>, mut viewer: ResMut<SeaViewer>) {
    let Some(camera) = cameras.iter().next() else {
        return;
    };
    viewer.position = camera.translation();
}

const WET_LENS_DRY_SECONDS: f32 = 2.0;

fn next_wet_lens(current: f32, submerged: bool, dt: f32) -> f32 {
    if submerged {
        1.0
    } else {
        (current - dt / WET_LENS_DRY_SECONDS).max(0.0)
    }
}

fn drive_underwater_post(
    time: Res<Time>,
    sea: Res<SeaState>,
    field: Res<DemoField>,
    bodies: Res<WaterBodies>,
    shared: Res<DemoWaterQuery>,
    surface: Option<Res<WaterSurface>>,
    materials: Option<Res<Assets<WaterMaterial>>>,
    quality: Option<Res<WaterQualityConfig>>,
    cameras: Query<(&GlobalTransform, Option<&Projection>), With<DemoCamera>>,
    mut post: Query<&mut UnderwaterPostProcess, With<DemoCamera>>,
) {
    let (Some((camera, projection)), Some(mut settings)) =
        (cameras.iter().next(), post.iter_mut().next())
    else {
        return;
    };
    let camera_at = camera.translation();
    let at = camera_at.xz();
    settings.time = time.elapsed_secs();
    settings.swells = sea.effective_swells();
    settings.shaft_steps = quality
        .as_deref()
        .map(|quality| {
            if quality.volumetric_underwater {
                quality.shaft_steps as f32
            } else {
                0.0
            }
        })
        .unwrap_or(settings.shaft_steps);
    settings.terrain_field = WorldField::default();
    if let (Some(surface), Some(materials)) = (surface.as_deref(), materials.as_deref()) {
        if let Some(material) = materials.get(&surface.material) {
            settings.terrain_field = material.extension.terrain_field;
        }
    }
    let Some(sample) = shared.query.sample(at) else {
        settings.enabled = 0;
        settings.eye_sub = 0.0;
        settings.wet_lens = next_wet_lens(settings.wet_lens, false, time.delta_secs());
        return;
    };
    let tide = sea.sea_level - sea.base_level;
    let still = field.surface_at(at.x, at.y).unwrap_or(sea.sea_level) + tide;
    settings.water_height = still;
    settings.eye_sub = sample.surface - camera_at.y;
    settings.wet_lens = next_wet_lens(settings.wet_lens, settings.eye_sub > 0.0, time.delta_secs());
    settings.optics = match bodies.get(sample.body) {
        Some(body) if body.kind != WaterBodyKind::Ocean => body.material.optics,
        _ => sea.optics,
    };
    settings.fft_swell_height = sample.surface - still;
    settings.fft_swell_slope = if sample.normal.y > 1.0e-6 {
        vec2(-sample.normal.x, -sample.normal.z) / sample.normal.y
    } else {
        Vec2::ZERO
    };
    settings.fft_on = u32::from(
        sample.body == WaterBodyId::OCEAN
            && sea.fft_enabled
            && sea.swells_enabled
            && shared.fft_live,
    ) as f32;
    let near_half_height = projection
        .map(|projection| match projection {
            Projection::Perspective(perspective) => perspective.near * (perspective.fov * 0.5).tan(),
            _ => 0.0,
        })
        .unwrap_or(0.0);
    settings.enabled = u32::from(
        camera_at.y < sample.surface + near_half_height + settings.meniscus_thickness,
    );
}

const LOOK_RADIANS_PER_SECOND: f32 = 1.2;

fn arrow_key_look(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    mut cameras: Query<(&mut Transform, &mut FreeCameraState), With<DemoCamera>>,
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

fn heightfield_mesh(bed: &Staircase, cells: u32, bounds_min: Vec2, size: Vec2) -> Mesh {
    let side = cells.max(2) as usize;
    let step = size / (side - 1) as f32;
    let mut positions = Vec::with_capacity(side * side);
    let mut normals = Vec::with_capacity(side * side);
    let mut uvs = Vec::with_capacity(side * side);
    let mut indices = Vec::with_capacity((side - 1) * (side - 1) * 6);
    for j in 0..side {
        for i in 0..side {
            let at = bounds_min + Vec2::new(i as f32, j as f32) * step;
            let height = bed.ground_height(at.x, at.y);
            let slope_x =
                bed.ground_height(at.x + step.x, at.y) - bed.ground_height(at.x - step.x, at.y);
            let slope_z =
                bed.ground_height(at.x, at.y + step.y) - bed.ground_height(at.x, at.y - step.y);
            positions.push([at.x, height, at.y]);
            normals.push(
                Vec3::new(-slope_x, 2.0 * step.x, -slope_z)
                    .normalize_or_zero()
                    .to_array(),
            );
            uvs.push([i as f32 / (side - 1) as f32, j as f32 / (side - 1) as f32]);
        }
    }
    let vertex = |i: usize, j: usize| -> u32 { (j * side + i) as u32 };
    for j in 0..side - 1 {
        for i in 0..side - 1 {
            indices.extend_from_slice(&[
                vertex(i, j),
                vertex(i, j + 1),
                vertex(i + 1, j + 1),
                vertex(i, j),
                vertex(i + 1, j + 1),
                vertex(i + 1, j),
            ]);
        }
    }
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

fn grid_quad(bounds: (Vec2, Vec2), level: f32, cells: usize) -> Mesh {
    let (min, max) = bounds;
    let side = cells.max(1) + 1;
    let span = max - min;
    let step = span / cells.max(1) as f32;
    let mut positions = Vec::with_capacity(side * side);
    let normals = vec![[0.0, 1.0, 0.0]; side * side];
    let mut uvs = Vec::with_capacity(side * side);
    let mut indices = Vec::with_capacity(cells * cells * 6);
    for j in 0..side {
        for i in 0..side {
            let at = min + vec2(i as f32 * step.x, j as f32 * step.y);
            positions.push([at.x, level, at.y]);
            uvs.push([i as f32 / cells as f32, j as f32 / cells as f32]);
        }
    }
    let vertex = |i: usize, j: usize| -> u32 { (j * side + i) as u32 };
    for j in 0..cells {
        for i in 0..cells {
            indices.extend_from_slice(&[
                vertex(i, j),
                vertex(i, j + 1),
                vertex(i + 1, j + 1),
                vertex(i, j),
                vertex(i + 1, j + 1),
                vertex(i + 1, j),
            ]);
        }
    }
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

fn brp_extras_plugin(
) -> bevy_brp_extras::BrpExtrasPlugin<bevy_brp_extras::PortConfigured> {
    let port = std::env::var("BRP_EXTRAS_PORT")
        .ok()
        .and_then(|value| value.parse::<u16>().ok())
        .unwrap_or(15711);
    bevy_brp_extras::BrpExtrasPlugin::with_port(port)
}

fn main() {
    let asset_plugin = AssetPlugin {
        file_path: asset_root(),
        ..default()
    };
    let mut app = App::new();
    app.add_plugins(DefaultPlugins.set(asset_plugin));
    embedded_asset!(app, "shaders/wet_sand.wesl");
    app.add_plugins(ShaderKitPlugin)
        .add_plugins(WaterKitPlugin)
        .add_plugins(WaterPlugin)
        .insert_resource(WaterQualityConfig {
            volumetric_underwater: true,
            ..default()
        })
        .add_plugins(BoatPlugin)
        .add_plugins(DemoPlugin)
        .add_plugins(FreeCameraPlugin)
        .add_plugins(MaterialPlugin::<SkyMaterial>::default())
        .add_plugins(MaterialPlugin::<TerrainWetMaterial>::default())
        .insert_resource(GlobalAmbientLight {
            color: Color::srgb(0.6, 0.72, 0.85),
            brightness: 260.0,
            ..default()
        })
        .add_plugins(brp_extras_plugin());
    register_scene_types(&mut app);
    app.add_systems(Startup, spawn_view);
    app.run();
}

fn register_scene_types(app: &mut App) {
    app.register_type::<Transform>()
        .register_type::<TransformTreeChanged>()
        .register_type::<GlobalTransform>()
        .register_type::<Name>()
        .register_type::<Children>()
        .register_type::<ChildOf>()
        .register_type::<Visibility>()
        .register_type::<InheritedVisibility>()
        .register_type::<ViewVisibility>()
        .register_type::<Aabb>()
        .register_type::<Mesh3d>()
        .register_type::<MeshMaterial3d<StandardMaterial>>()
        .register_type::<MeshMaterial3d<TerrainWetMaterial>>()
        .register_type::<EnvironmentMapLight>()
        .register_type::<GltfExtras>()
        .register_type::<GltfSceneExtras>()
        .register_type::<GltfSceneName>()
        .register_type::<GltfMeshExtras>()
        .register_type::<GltfMeshName>()
        .register_type::<GltfMaterialExtras>()
        .register_type::<GltfMaterialName>();
}

fn asset_root() -> String {
    let beside_manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../example_assets");
    let base = bevy_shader_kit::root_base("example_assets").unwrap_or(beside_manifest);
    let absolute = std::path::absolute(&base).unwrap_or(base);
    absolute.display().to_string().replace('\\', "/")
}

fn spawn_view(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut sky_materials: ResMut<Assets<SkyMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    let atmosphere = SkyAtmosphere {
        sun_direction: Vec3::new(-0.35, 0.6, 0.25).normalize(),
        ..default()
    };
    let sky = images.add(sky_cubemap(&SkySample::of(&atmosphere)));

    commands.spawn((
        Name::new("Demo Camera"),
        Camera3d::default(),
        Tonemapping::AcesFitted,
        Projection::Perspective(PerspectiveProjection {
            far: 24000.0,
            ..default()
        }),
        DepthPrepass,
        ScreenSpaceTransmission::default(),
        DemoCamera,
        UnderwaterPostProcess::default(),
        FreeCamera {
            walk_speed: 25.0,
            run_speed: 120.0,
            ..default()
        },
        EnvironmentMapLight {
            diffuse_map: sky.clone(),
            specular_map: sky,
            intensity: DEMO_SUN_ILLUMINANCE * SKY_IBL_PER_LUX,
            ..default()
        },
        Transform::from_xyz(-390.0, 215.0, 390.0).looking_at(Vec3::new(20.0, 0.0, -20.0), Vec3::Y),
    ));

    commands.spawn((
        DirectionalLight {
            color: Color::srgb(0.98, 0.95, 0.82),
            illuminance: DEMO_SUN_ILLUMINANCE,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(0.0, 0.0, 0.0).looking_at(Vec3::new(0.35, -0.6, -0.25), Vec3::Y),
    ));

    commands.spawn((
        Name::new("SkyBox"),
        Mesh3d(meshes.add(Cuboid::new(2.0, 1.0, 1.0))),
        MeshMaterial3d(sky_materials.add(SkyMaterial {
            base: StandardMaterial {
                cull_mode: None,
                ..default()
            },
            extension: SkyExt { atmosphere },
        })),
        Transform::from_scale(Vec3::splat(12000.0)),
        NotShadowCaster,
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::time::TimeUpdateStrategy;
    use crate::boat::{HULL_BEAM, patrol_circuit};
    use crate::rocks::RockSeat;
    use world_water::{
        BodyOverrideChannels, FftWaterParams, RippleSet, SwellSet, SwellWave, WakeSet,
        WaterMaterialExt, WaterParams, WaveSpectrumWeights,
    };

    fn world() -> (Staircase, WaterBodies, DemoField) {
        let route = SampledSpline::from_spec(&SplineSpec::new(river_knots()))
            .expect("the river spline has enough knots to compile");
        let staircase = Staircase::terrace().with_river(&route, river_plunge());
        let bodies = demo_bodies();
        let (field, _) = DemoField::bake(&staircase, &bodies);
        (staircase, bodies, field)
    }

    #[test]
    fn the_terrace_steps_down_towards_the_sea() {
        let staircase = Staircase::terrace();
        let ground: Vec<f32> = [0.0, 80.0, 120.0, 200.0, 290.0]
            .iter()
            .map(|out| staircase.ground_height(*out, 40.0))
            .collect();
        assert_eq!(ground, vec![12.0, 7.0, 2.0, -3.0, -9.0]);
    }

    fn ramp_grid(resolution: u32) -> (WorldGridSpec, Vec<f32>) {
        let size = Vec2::splat(resolution as f32 * 2.0);
        let spec = WorldGridSpec::new(UVec2::splat(resolution), -size * 0.5, size);
        let values = (0..resolution)
            .flat_map(|row| (0..resolution).map(move |column| column as f32 + row as f32 * 4.0))
            .collect();
        (spec, values)
    }

    fn cell_centres(spec: &WorldGridSpec) -> (Vec2, Vec2) {
        let west = spec.bounds_min + Vec2::splat(0.5) * spec.cell;
        (west, west + Vec2::X * spec.cell.x)
    }

    #[test]
    fn the_query_reads_between_cells_not_inside_one() {
        let (spec, values) = ramp_grid(8);
        let (west, east) = cell_centres(&spec);
        let slot = spec.cell_index(west.x, west.y);
        let read = blend_corners(&spec, &values, west.lerp(east, 0.5), slot).expect("a wet grid");
        assert!(
            (read - 0.5).abs() < 1.0e-5,
            "halfway between 0 and 1 reads a half: {read}"
        );
    }

    #[test]
    fn a_dry_neighbour_does_not_drag_the_read() {
        let (spec, mut values) = ramp_grid(8);
        values[1] = f32::NAN;
        let (west, east) = cell_centres(&spec);
        let slot = spec.cell_index(west.x, west.y);
        let read = blend_corners(&spec, &values, west.lerp(east, 0.5), slot)
            .expect("the cell itself is wet");
        assert_eq!(read, 0.0, "a dry corner falls back to the cell's own level");
    }

    #[test]
    fn a_dry_cell_reads_nothing() {
        let (spec, mut values) = ramp_grid(8);
        values[0] = f32::NAN;
        let at = spec.bounds_min + Vec2::splat(0.5) * spec.cell;
        assert!(blend_corners(&spec, &values, at, 0).is_none());
    }

    #[test]
    fn the_pits_cut_the_lake_beds_out_of_the_steps() {
        let staircase = Staircase::terrace();
        assert_eq!(staircase.ground_height(0.0, 0.0), 8.0);
        assert_eq!(staircase.ground_height(80.0, 0.0), 3.0);
        assert_eq!(staircase.ground_height(-120.0, 0.0), -2.0);
    }

    #[test]
    fn the_west_side_ramps_gently_to_the_sea() {
        let staircase = Staircase::terrace();
        assert!(
            (staircase.ground_height(-100.0, 0.0) - COAST_TOP).abs() < 1.0e-4,
            "the coast starts level with the +7 step"
        );
        assert!(
            (staircase.ground_height(-300.0, 0.0) - COAST_FLOOR).abs() < 1.0e-4,
            "the coast settles onto the outer sea floor at the world edge"
        );
        assert!(staircase.ground_height(-190.0, 0.0) > 0.0);
        assert!(staircase.ground_height(-200.0, 0.0) < 0.0);
        let mut previous = staircase.ground_height(-100.0, 60.0);
        let mut x = -105.0;
        while x > -300.0 {
            let next = staircase.ground_height(x, 60.0);
            assert!(next < previous, "the coast only falls as it runs seaward");
            assert!(
                previous - next < 1.5,
                "the coast is a ramp, not a cliff: {previous} -> {next}"
            );
            previous = next;
            x -= 5.0;
        }
    }

    #[test]
    fn the_patrol_circuit_stays_afloat() {
        let staircase = Staircase::terrace();
        let route = patrol_circuit();
        let lap = route.total_length();
        for step in 0..240 {
            let at = route.sample_at_distance(step as f32 * lap / 240.0).position;
            assert!(
                staircase.ground_height(at.x, at.z) < SEA_LEVEL - 0.5,
                "the patrol circuit runs aground at ({}, {})",
                at.x,
                at.z
            );
        }
    }

    fn rock_world() -> (Staircase, RiverRoute) {
        let route = SampledSpline::from_spec(&SplineSpec::new(river_knots()))
            .expect("the river spline has enough knots to compile");
        (
            Staircase::terrace().with_river(&route, river_plunge()),
            RiverRoute(route),
        )
    }

    #[test]
    fn no_rock_crowds_the_patrol_circuit() {
        let (staircase, river) = rock_world();
        let rocks = place_rocks(&staircase, &river);
        let route = patrol_circuit();
        let lap = route.total_length();
        for step in 0..360 {
            let at = route
                .sample_at_distance(step as f32 * lap / 360.0)
                .position
                .xz();
            for rock in &rocks {
                let clearance = rock.footprint(at);
                assert!(
                    clearance > HULL_BEAM * 2.0,
                    "the {} at ({}, {}) crowds the patrol circuit at ({}, {}): {} m clear",
                    rock.asset.path,
                    rock.center.x,
                    rock.center.z,
                    at.x,
                    at.y,
                    clearance
                );
            }
        }
    }

    #[test]
    fn every_rock_breaks_the_surface_it_sits_in() {
        let (staircase, river) = rock_world();
        for rock in place_rocks(&staircase, &river) {
            if matches!(rock.seat, RockSeat::Embedded(_)) {
                continue;
            }
            assert!(
                rock.crown() > rock.still_level,
                "the {} at ({}, {}) drowns: crown {} under water at {}",
                rock.asset.path,
                rock.center.x,
                rock.center.z,
                rock.crown(),
                rock.still_level
            );
        }
    }

    #[test]
    fn the_coast_cluster_straddles_the_east_shoreline() {
        let (staircase, river) = rock_world();
        let coast: Vec<_> = place_rocks(&staircase, &river)
            .into_iter()
            .filter(|rock| rock.center.x > 135.0 && rock.center.x < 200.0)
            .collect();
        assert!(coast.len() >= 6, "the east coast carries a cluster");
        assert!(
            coast.iter().all(|rock| rock.center.z.abs() <= 110.0),
            "the cluster stays inside the surveyed shore band"
        );
        assert!(
            coast
                .iter()
                .all(|rock| rock.center.y > -1.5 && rock.center.y < 1.5),
            "the cluster sits half-submerged: {:?}",
            coast
                .iter()
                .map(|rock| (rock.center.x, rock.center.y))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn the_sea_stacks_stand_outside_the_boat_path() {
        let (staircase, river) = rock_world();
        let stacks: Vec<_> = place_rocks(&staircase, &river)
            .into_iter()
            .filter(|rock| rock.center.x >= 205.0)
            .collect();
        assert!(stacks.len() >= 2, "sea stacks rise beyond the circuit");
        assert!(
            stacks
                .iter()
                .all(|rock| rock.center.x <= 235.0 && rock.center.z.abs() <= 80.0),
            "the stacks stay in the surveyed bay"
        );
    }

    #[test]
    fn the_obstacle_field_covers_every_rock() {
        let (staircase, river) = rock_world();
        let rocks = place_rocks(&staircase, &river);
        let field = bake_rock_field(&rocks);
        for rock in &rocks {
            let read = field.sample_at(vec2(rock.center.x, rock.center.z));
            assert!(
                read.distance < 0.0,
                "the {} at ({}, {}) is missing from the obstacle map",
                rock.asset.path,
                rock.center.x,
                rock.center.z
            );
        }
    }

    #[test]
    fn the_coast_fades_into_the_stepped_sides() {
        let staircase = Staircase::terrace();
        assert!(
            (staircase.ground_height(-200.0, 240.0) + 3.0).abs() < 1.0e-4,
            "the diagonal corner keeps the stepped -3 shelf"
        );
        assert!(
            staircase.ground_height(-200.0, 0.0) > -2.0,
            "while the open -X face rides the ramp"
        );
    }

    #[test]
    fn the_wet_sand_shader_binds_the_wetness_fields() {
        let shader = include_str!("shaders/wet_sand.wesl");
        assert!(
            shader.contains("@binding(121)"),
            "the wet levels ride in the material bind group"
        );
        assert!(shader.contains("terrain_height_at(pbr_input.world_position.xz)"));
        assert!(shader.contains("flood_depth_at(pbr_input.world_position.xz)"));
        assert!(
            shader.contains("wetness_at("),
            "the demo look rides the library's wetness math"
        );
        assert!(
            shader.contains("apply_wet_pbr("),
            "and the library's wet PBR response"
        );
        assert!(
            shader.contains("pbr_input.material.reflectance = wet_pbr.reflectance;"),
            "the wet response writes back through the material"
        );
        let wetness = include_str!(
            "../../../modules/world_water/src/shaders/water/wetness.wesl"
        );
        assert!(
            wetness.contains("max(water_height, wetness_height)"),
            "the wet band rides the higher of the sea level and the soaked line"
        );
        assert!(wetness.contains("const WET_DARKEN: f32 = 0.44;"));
        assert!(wetness.contains("const WET_ROUGHNESS: f32 = 0.06;"));
        assert!(wetness.contains("const WET_REFLECTANCE: f32 = 0.65;"));
    }

    #[test]
    fn the_wet_sand_shader_validates_as_wgsl() {
        use bevy_shader_kit::test_utils::{MultiRootResolver, transpile_with_defs};
        let manifest = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let resolver = MultiRootResolver::new()
            .with_package("world_water", manifest.join("../../modules/world_water/src"))
            .with_package("world_water_example", manifest.join("src"))
            .with_package(
                "bevy_shader_kit",
                manifest.join("../../crates/bevy_shader_kit/src"),
            )
            .with_bevy_stubs();
        let source = include_str!("shaders/wet_sand.wesl");
        resolver
            .validate("world_water_example", "shaders/wet_sand", source)
            .unwrap_or_else(|error| panic!("wet_sand.wesl failed WGSL validation:\n{error}"));
        let wgsl = transpile_with_defs(
            &resolver,
            "world_water_example",
            "shaders/wet_sand",
            &[],
            true,
        )
        .expect("the wet sand shader transpiles");
        assert!(
            wgsl.contains("terrain_height_at"),
            "the wet band must follow the same ground the water shades against"
        );
        assert!(
            wgsl.contains("flood_depth_at"),
            "standing flood must soak the sand"
        );
    }

    #[test]
    fn every_lake_floats_above_its_bed() {
        let (_, bodies, field) = world();
        for (centre, level) in [
            (Vec2::ZERO, LAKE_CROWN_LEVEL),
            (Vec2::new(80.0, 0.0), LAKE_TERRACE_LEVEL),
            (Vec2::new(-120.0, 0.0), LAKE_SHORE_LEVEL),
        ] {
            let body = bodies.body_at(centre).expect("a body covers the lake");
            assert_eq!(body.kind, WaterBodyKind::LakeBasin, "{centre}");
            assert_eq!(body.base_level, level);
            let surface = field
                .surface_at(centre.x, centre.y)
                .expect("the lake is wet");
            assert!(
                (surface - level).abs() < 1.0e-4,
                "{centre} floats on its level"
            );
        }
    }

    #[test]
    fn the_river_ribbon_holds_water_across_the_terrace() {
        let (staircase, bodies, field) = world();
        let on_course = Vec2::new(72.0, -46.0);
        assert_eq!(
            bodies.body_at(on_course).map(|b| b.kind),
            Some(WaterBodyKind::RiverSpline)
        );
        let surface = field
            .surface_at(on_course.x, on_course.y)
            .expect("the river floats");
        assert!(
            (surface - 7.3).abs() < 0.5,
            "the crown reach floats near its knot: {surface}"
        );
        let query = field.water_query(&demo_sea(), staircase.clone(), &BakedSwell::default(), None, 0.0);
        let sample = query.sample(on_course).expect("the river is water");
        assert!(
            sample.velocity.length() > 0.5,
            "the baked river carries its flow to the water query: {:?}",
            sample.velocity
        );
    }

    #[test]
    fn the_river_falls_into_its_plunge_pool() {
        let (staircase, _, field) = world();
        let crown = field
            .surface_at(30.0, -15.0)
            .expect("the crown reach floats");
        let estuary = field
            .surface_at(150.0, -113.0)
            .expect("the estuary floats");
        assert!(
            crown > estuary + 5.0,
            "the river descends to the sea: {crown} -> {estuary}"
        );
        let foot = river_knots()[4];
        assert!(
            staircase.ground_height(foot.x, foot.z) <= PLUNGE_POOL_FLOOR + 0.1,
            "the fall scoops a plunge pool"
        );
        let chute = field.flow_at(foot.x, foot.z);
        let upper = field.flow_at(50.0, -27.0);
        assert!(
            chute.length() > upper.length(),
            "the chute rushes faster than the crown: {chute:?} vs {upper:?}"
        );
    }

    #[test]
    fn the_coastal_field_bakes_the_terrace_cliffs() {
        let route = SampledSpline::from_spec(&SplineSpec::new(river_knots()))
            .expect("the river spline has enough knots to compile");
        let staircase = Staircase::terrace().with_river(&route, river_plunge());
        let coastal = bake_coastal_field(
            &staircase,
            SEA_LEVEL,
            Vec2::X,
            WorldGridSpec::new(
                UVec2::splat(128),
                Vec2::splat(-WORLD_HALF),
                Vec2::splat(2.0 * WORLD_HALF),
            ),
        );
        let foot = coastal.sample_at(vec2(146.0, 0.0));
        assert!(foot.sdf > 0.0, "the terrace foot sits in the sea: {}", foot.sdf);
        assert!(
            foot.cliff > 0.25,
            "the terrace edge bakes a cliff: {}",
            foot.cliff
        );
        let beach = coastal.sample_at(vec2(-230.0, 0.0));
        assert!(
            beach.sdf > 0.0 && beach.cliff < 0.2,
            "the west ramp is a beach, not a cliff: sdf {} cliff {}",
            beach.sdf,
            beach.cliff
        );
    }

    #[test]
    fn the_hull_rides_the_swells_not_a_flat_sea() {
        let (staircase, _, field) = world();
        let sea = demo_sea();
        let baked = BakedSwell::default();
        let at = Vec2::new(200.0, 0.0);
        let readings: Vec<(f32, f32, f32)> = (0..12)
            .map(|hour| {
                let query = field.water_query(&sea, staircase.clone(), &baked, None, hour as f32);
                let stern = query.sample(at).expect("open sea");
                let bow = query.sample(at + Vec2::Y * HULL_LENGTH).expect("open sea");
                (
                    stern.surface,
                    stern.normal.y,
                    (bow.surface - stern.surface).abs(),
                )
            })
            .collect();
        assert!(
            readings
                .windows(2)
                .any(|pair| (pair[0].0 - pair[1].0).abs() > 0.05),
            "the water a hull samples must rise and fall with the swells: {readings:?}"
        );
        assert!(
            readings.iter().any(|(_, up, _)| *up < 0.9999),
            "and the surface it samples must lean, not stand straight up: {readings:?}"
        );
        assert!(
            readings.iter().any(|(_, _, keel)| *keel > 0.05),
            "a hull as long as the pinnace must find one end above the other, or it never \
             pitches: {readings:?}"
        );
    }

    #[test]
    fn the_open_sea_query_matches_the_rendered_sea_surface() {
        let (staircase, _, field) = world();
        let sea = demo_sea();
        let baked = BakedSwell::default();
        for at in [
            Vec2::new(200.0, 0.0),
            Vec2::new(-200.0, 0.0),
            Vec2::new(0.0, 250.0),
        ] {
            for hour in 0..4 {
                let time = hour as f32;
                let sampled = field
                    .water_query(&sea, staircase.clone(), &baked, None, time)
                    .sample(at)
                    .expect("open sea");
                let rendered = sea.shore_surface_height_at(&staircase, at.x, at.y, time);
                assert!(
                    (sampled.surface - rendered).abs() < 1.0e-3,
                    "{at} at {time}s: the query reads {} but the sea renders {rendered}",
                    sampled.surface
                );
            }
        }
    }

    #[test]
    fn the_coastal_swash_reaches_the_query() {
        let (staircase, _, field) = world();
        let baked = BakedSwell::default();
        let surf = Vec2::new(-200.0, 0.0);
        let coasted = demo_sea();
        let beachless = SeaState {
            coast_enabled: false,
            ..demo_sea()
        };
        let readings: Vec<(f32, f32)> = (0..8)
            .map(|hour| {
                let time = hour as f32;
                let with = field
                    .water_query(&coasted, staircase.clone(), &baked, None, time)
                    .sample(surf)
                    .expect("the surf is water");
                let without = field
                    .water_query(&beachless, staircase.clone(), &baked, None, time)
                    .sample(surf)
                    .expect("the surf is water");
                (with.surface, without.surface)
            })
            .collect();
        assert!(
            readings
                .iter()
                .any(|(with, without)| (with - without).abs() > 0.01),
            "the swash a hull rides must be the swash the coast draws: {readings:?}"
        );
    }

    #[test]
    fn the_ocean_gives_way_where_the_other_bodies_are() {
        let (_, bodies, _) = world();
        for at in [
            Vec2::ZERO,
            Vec2::new(80.0, 0.0),
            Vec2::new(-124.0, 0.0),
            Vec2::new(72.0, -46.0),
        ] {
            assert_ne!(
                bodies.body_at(at).map(|body| body.id),
                Some(WaterBodyId::OCEAN),
                "{at} belongs to a body of its own"
            );
        }
        assert_eq!(
            bodies.body_at(Vec2::new(200.0, 0.0)).map(|body| body.id),
            Some(WaterBodyId::OCEAN)
        );
    }

    #[test]
    fn an_inland_sample_reports_its_own_body_and_depth() {
        let (staircase, _, field) = world();
        let query = field.water_query(&demo_sea(), staircase.clone(), &BakedSwell::default(), None, 0.0);
        let lake = Vec2::ZERO;
        let sample = query.sample(lake).expect("the crown lake is water");
        assert_eq!(sample.body, WaterBodyId(1));
        let bed = staircase.ground_height(lake.x, lake.y);
        assert!(
            (sample.depth - (LAKE_CROWN_LEVEL - bed)).abs() < 0.25,
            "the crown lake is shallow fill, not a borrowed sea depth: {}",
            sample.depth
        );
        assert!(
            (sample.surface - LAKE_CROWN_LEVEL).abs() < 1.0e-4,
            "no ocean swell rides a mountain lake: {}",
            sample.surface
        );
        assert_eq!(sample.normal, Vec3::Y);
        let open = query.sample(Vec2::new(200.0, 0.0)).expect("open sea");
        assert_eq!(open.body, WaterBodyId::OCEAN);
        assert!(
            (open.depth - (SEA_LEVEL - staircase.ground_height(200.0, 0.0))).abs() < 0.25,
            "the sea samples its own depth: {}",
            open.depth
        );
    }

    #[test]
    fn a_body_surface_replays_the_sea_material_every_frame() {
        let mut bodies = demo_bodies();
        bodies
            .get_mut(WaterBodyId(1))
            .expect("the crown lake")
            .material
            .waves = WaveSpectrumWeights {
            gerstner: 0.5,
            fft: 0.5,
            fbm_amplitude: 0.1,
            fbm_frequency: 0.2,
            fbm_speed: 0.3,
            ..default()
        };
        bodies
            .get_mut(WaterBodyId(1))
            .expect("the crown lake")
            .material
            .overrides = BodyOverrideChannels {
            reflection: 0.5,
            roughness_scale: 2.0,
            ..default()
        };
        let mut swells = SwellSet::default();
        swells.count = 1;
        swells.waves[0] = SwellWave {
            direction: Vec2::X,
            amplitude: 2.0,
            wavelength: 60.0,
            speed: 1.0,
            steepness: 0.6,
            pad0: 0.0,
            pad1: 0.0,
        };
        let mut water = Assets::<WaterMaterial>::default();
        let sea_material = water.add(WaterMaterial {
            base: StandardMaterial {
                reflectance: 0.4,
                ..default()
            },
            extension: WaterMaterialExt {
                params: WaterParams {
                    wave_energy: 2.0,
                    ..default()
                },
                swells,
                fft_params: FftWaterParams {
                    swell_strength: 0.8,
                    ..default()
                },
                ..default()
            },
        });
        let body_material = water.add(WaterMaterial::default());
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(bodies)
            .insert_resource(demo_sea())
            .insert_resource(WaterSurface {
                material: sea_material.clone(),
            })
            .insert_resource(water)
            .add_systems(Update, sync_body_surfaces);
        app.world_mut().spawn((
            BodySurface {
                id: WaterBodyId(1),
                level: 0.0,
                flow: Vec2::ZERO,
            },
            MeshMaterial3d(body_material.clone()),
        ));
        app.update();

        let synced = {
            let materials = app.world().resource::<Assets<WaterMaterial>>();
            let sea = materials.get(&sea_material).unwrap();
            let want = (sea.base.perceptual_roughness * 2.0).clamp(0.0, 1.0);
            let material = materials.get(&body_material).unwrap();
            assert!(
                (material.extension.swells.waves[0].amplitude - 1.0).abs() < 1.0e-6,
                "the gerstner weight scales the swell set"
            );
            assert!(
                (material.extension.swells.waves[0].steepness - 0.3).abs() < 1.0e-6,
                "and its steepness with it"
            );
            assert!(
                (material.extension.params.wave_energy - 1.0).abs() < 1.0e-6,
                "the fft weight scales the sea's own energy, not replaces it"
            );
            assert!(
                (material.extension.fft_params.swell_strength - 0.4).abs() < 1.0e-6,
                "and the baked fft strengths"
            );
            assert!(
                (material.extension.detail_settings.normal_gain - 0.1).abs() < 1.0e-6
                    && (material.extension.detail_settings.detail_scale - 0.2).abs() < 1.0e-6
                    && (material.extension.detail_settings.flow_speed - 0.3).abs() < 1.0e-6,
                "the fbm weights drive the detail layer"
            );
            assert!(
                (material.base.reflectance - 0.2).abs() < 1.0e-6
                    && (material.base.perceptual_roughness - want).abs() < 1.0e-6,
                "the override channels reach the base material"
            );
            assert!((material.extension.params.water_height - LAKE_CROWN_LEVEL).abs() < 1.0e-6);
            material.clone()
        };
        assert_eq!(synced.extension.params.time, 0.0);

        app.world_mut()
            .resource_mut::<Assets<WaterMaterial>>()
            .get_mut(&sea_material)
            .expect("the sea material")
            .extension
            .params
            .time = 7.0;
        app.update();

        let material = app
            .world()
            .resource::<Assets<WaterMaterial>>()
            .get(&body_material)
            .expect("the body material");
        assert!(
            (material.extension.params.time - 7.0).abs() < 1.0e-6,
            "an inland surface keeps replaying the sea material, it does not freeze at frame one"
        );
    }

    #[test]
    fn inland_bodies_carry_no_ocean_swells_but_do_carry_ripples() {
        let bodies = demo_bodies();
        for id in [WaterBodyId(1), WaterBodyId(2), WaterBodyId(3), WaterBodyId(4)] {
            let waves = bodies.get(id).expect("a demo body").material.waves;
            assert_eq!(waves.fft, 0.0, "an inland body never borrows the ocean fft");
            assert_eq!(waves.gerstner, 0.0, "an inland body never borrows the ocean swells");
        }
        assert!(
            bodies.get(WaterBodyId::OCEAN).expect("the ocean").material.waves.fft > 0.0,
            "the ocean keeps its swells"
        );

        let mut water = Assets::<WaterMaterial>::default();
        let sea_material = water.add(WaterMaterial {
            extension: WaterMaterialExt {
                waves: RippleSet { count: 1, ..default() },
                wakes: WakeSet { surge_count: 2, ..default() },
                ..default()
            },
            ..default()
        });
        let body_material = water.add(WaterMaterial::default());
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(bodies)
            .insert_resource(demo_sea())
            .insert_resource(WaterSurface {
                material: sea_material.clone(),
            })
            .insert_resource(water)
            .add_systems(Update, sync_body_surfaces);
        app.world_mut().spawn((
            BodySurface {
                id: WaterBodyId(1),
                level: 0.0,
                flow: Vec2::ZERO,
            },
            MeshMaterial3d(body_material.clone()),
        ));
        app.update();

        let material = app
            .world()
            .resource::<Assets<WaterMaterial>>()
            .get(&body_material)
            .expect("the body material");
        assert_eq!(
            material.extension.waves.count, 1,
            "a splash in a lake shows on that lake"
        );
        assert_eq!(
            material.extension.wakes.surge_count, 2,
            "a wake in a lake shows on that lake"
        );
    }

    #[test]
    fn diving_the_camera_under_the_sea_turns_on_the_post_process() {
        let (staircase, bodies, field) = world();
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(staircase)
            .insert_resource(bodies)
            .insert_resource(field)
            .insert_resource(demo_sea())
            .insert_resource(DemoWaterQuery::default())
            .add_systems(
                Update,
                (rebuild_demo_water_query, drive_underwater_post).chain(),
            );
        let camera = app
            .world_mut()
            .spawn((
                DemoCamera,
                UnderwaterPostProcess::default(),
                Transform::from_xyz(200.0, 5.0, 0.0),
                GlobalTransform::from_xyz(200.0, 5.0, 0.0),
            ))
            .id();
        app.update();
        assert_eq!(
            app.world()
                .get::<UnderwaterPostProcess>(camera)
                .expect("the camera carries the post process")
                .enabled,
            0,
            "a camera above the sea stays dry"
        );

        app.world_mut()
            .get_mut::<Transform>(camera)
            .expect("the camera")
            .translation
            .y = -1.0;
        *app.world_mut()
            .get_mut::<GlobalTransform>(camera)
            .expect("the camera") = GlobalTransform::from_xyz(200.0, -1.0, 0.0);
        app.update();

        let post = app
            .world()
            .get::<UnderwaterPostProcess>(camera)
            .expect("the camera carries the post process");
        assert_eq!(
            post.enabled, 1,
            "a camera under the surface goes underwater"
        );
        assert!(
            (post.water_height - SEA_LEVEL).abs() < 1.0e-6,
            "the still sea level drives the meniscus: {}",
            post.water_height
        );
        assert_eq!(post.fft_on, 0.0, "no baked fft means no fft meniscus");
    }

    #[test]
    fn the_wet_lens_dries_two_seconds_after_emergence() {
        let (staircase, bodies, field) = world();
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(staircase)
            .insert_resource(bodies)
            .insert_resource(field)
            .insert_resource(demo_sea())
            .insert_resource(DemoWaterQuery::default())
            .insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_secs_f32(0.25),
            ))
            .add_systems(
                Update,
                (rebuild_demo_water_query, drive_underwater_post).chain(),
            );
        let camera = app
            .world_mut()
            .spawn((
                DemoCamera,
                UnderwaterPostProcess::default(),
                Transform::from_xyz(200.0, -1.0, 0.0),
                GlobalTransform::from_xyz(200.0, -1.0, 0.0),
            ))
            .id();
        app.update();
        assert!(
            app.world()
                .get::<UnderwaterPostProcess>(camera)
                .expect("the camera carries the post process")
                .wet_lens
                > 0.9,
            "a submerged lens is fully wet"
        );

        app.world_mut()
            .get_mut::<Transform>(camera)
            .expect("the camera")
            .translation
            .y = 5.0;
        *app.world_mut()
            .get_mut::<GlobalTransform>(camera)
            .expect("the camera") = GlobalTransform::from_xyz(200.0, 5.0, 0.0);
        for _ in 0..4 {
            app.update();
        }
        let half = app
            .world()
            .get::<UnderwaterPostProcess>(camera)
            .expect("the camera carries the post process")
            .wet_lens;
        assert!(
            (half - 0.5).abs() < 0.01,
            "one second above the surface leaves half the film: {half}"
        );
        for _ in 0..4 {
            app.update();
        }
        let dry = app
            .world()
            .get::<UnderwaterPostProcess>(camera)
            .expect("the camera carries the post process")
            .wet_lens;
        assert_eq!(dry, 0.0, "the lens dries out two seconds after surfacing");
    }

    #[test]
    fn dry_ground_never_reports_a_surface() {
        let (_, _, field) = world();
        assert!(
            field.surface_at(0.0, 40.0).is_none(),
            "the pit rim stays dry"
        );
        assert!(
            field.surface_at(100.0, 60.0).is_none(),
            "the step between lakes stays dry"
        );
        assert!(
            field.surface_at(290.0, 290.0).is_some(),
            "the outer ring is sea"
        );
    }

    #[test]
    fn the_open_water_around_the_terrace_never_runs_aground() {
        let (_, _, field) = world();
        let mut ring = Vec::new();
        for step in 0..=8 {
            let along = -240.0 + step as f32 * 60.0;
            ring.push(Vec2::new(-200.0, along));
            ring.push(Vec2::new(240.0, along));
            if along >= -190.0 {
                ring.push(Vec2::new(along, -240.0));
                ring.push(Vec2::new(along, 240.0));
            }
        }
        for at in ring {
            assert!(
                field.surface_at(at.x, at.y).is_some(),
                "the ring of sea outside the terrace, at {at}"
            );
        }
    }

    #[test]
    fn the_field_spans_the_whole_terrace() {
        let (staircase, _, field) = world();
        assert_eq!(field.heights.len(), (FIELD_CELLS * FIELD_CELLS) as usize);
        assert_eq!(field.depths.len(), field.heights.len());
        assert_eq!(field.world_field().bounds_min, Vec2::splat(-WORLD_HALF));
        assert!(
            field
                .heights
                .iter()
                .zip(field.spill.iter())
                .all(|(height, spill)| *spill >= *height - 1.0e-6),
            "every cell spills at or above its own floor"
        );
        for pit in &staircase.pits {
            let center = (pit.min + pit.max) * 0.5;
            let slot = field
                .cell_of(center.x, center.y)
                .expect("a pit centre is inside the field");
            assert!(
                field.spill[slot] > field.heights[slot],
                "the pit at {center} is dug below its rim: floor {}, rim {}",
                field.heights[slot],
                field.spill[slot],
            );
        }
        assert_eq!(staircase.texel() * field.resolution.as_vec2(), field.size);
    }

    #[test]
    fn the_sea_ring_depths_ignore_the_inland_bodies() {
        let (_, _, field) = world();
        for at in [Vec2::ZERO, Vec2::new(80.0, 0.0), Vec2::new(-120.0, 0.0)] {
            let slot = field.cell_of(at.x, at.y).unwrap();
            assert!(
                field.surface_at(at.x, at.y).is_some(),
                "{at} is inland water"
            );
            assert!(
                field.depths[slot] <= 0.0,
                "the sea ring must not paint a surface under {at}: {}",
                field.depths[slot]
            );
        }
    }

    #[test]
    fn the_ocean_yields_to_lake_shore() {
        let staircase = Staircase::terrace();
        let sea = SeaState::default();
        let reach = sea.sea_level + sea.tide_amplitude + sea.max_crest_height();
        let (min, max) = LAKE_SHORE;
        for at in [
            min,
            max,
            vec2(min.x, max.y),
            vec2(max.x, min.y),
            (min + max) * 0.5,
        ] {
            assert!(
                staircase.spill_height(at.x, at.y) > reach,
                "the ocean clipmap would render through Lake Shore at {at}: rim {}, reach {reach}",
                staircase.spill_height(at.x, at.y),
            );
        }
    }

    #[test]
    fn the_staircase_lands_on_the_terrain_grid() {
        let staircase = Staircase::terrace();
        for step in &staircase.steps {
            let units = step.half / TERRAIN_STEP;
            assert!(
                (units - units.round()).abs() < 1.0e-4,
                "step edge {} is a whole number of terrain cells",
                step.half
            );
        }
        for pit in &staircase.pits {
            for edge in [pit.min.x, pit.min.y, pit.max.x, pit.max.y] {
                let units = edge / TERRAIN_STEP;
                assert!(
                    (units - units.round()).abs() < 1.0e-4,
                    "pit edge {edge} is a whole number of terrain cells"
                );
            }
        }
    }

    #[test]
    fn the_lake_surfaces_are_subdivided_for_waves() {
        let mesh = grid_quad(LAKE_CROWN, LAKE_CROWN_LEVEL, LAKE_CELLS);
        let positions = mesh
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .expect("the lake mesh has positions");
        assert_eq!(
            positions.len(),
            (LAKE_CELLS + 1) * (LAKE_CELLS + 1),
            "a subdivided grid, not two triangles"
        );
    }

    fn ripple_app() -> App {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<RippleField>()
            .insert_resource(TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_secs_f32(0.5),
            ))
            .add_systems(Update, trail_bow_ripples);
        app
    }

    #[test]
    fn a_sailing_hull_trails_a_ripple_every_few_metres() {
        let mut app = ripple_app();
        let hull = app
            .world_mut()
            .spawn((Transform::default(), BowWake::default()))
            .id();
        app.update();
        assert!(
            app.world().resource::<RippleField>().waves.is_empty(),
            "the first frame only records where the hull started"
        );

        for step in 1..=4 {
            app.world_mut()
                .get_mut::<Transform>(hull)
                .unwrap()
                .translation = Vec3::X * (step as f32 * 2.0);
            app.update();
        }

        let field = app.world().resource::<RippleField>();
        assert_eq!(field.waves.len(), 2, "8 m of travel at 3 m spacing");
        assert!(
            field.waves.iter().all(|wave| wave.strength > 0.0),
            "a moving hull splashes harder than nothing"
        );
        assert!(
            field
                .waves
                .iter()
                .all(|wave| wave.radius == BOW_RIPPLE_RADIUS),
            "the bow ripple carries the hull radius"
        );
        assert!(
            field
                .waves
                .iter()
                .all(|wave| (wave.origin.y - BOW_OFFSET.z).abs() < 1.0e-5),
            "ripples trail the bow, not the hull centre"
        );
    }

    #[test]
    fn a_moored_hull_stops_trailing_ripples() {
        let mut app = ripple_app();
        app.world_mut()
            .spawn((Transform::from_xyz(4.0, 0.0, 1.0), BowWake::default()));
        for _ in 0..6 {
            app.update();
        }
        assert!(
            app.world().resource::<RippleField>().waves.is_empty(),
            "a hull that never moves never pays out a ripple"
        );
    }

    fn cubemap_texel(image: &Image, face: usize, row: u32, column: u32) -> Vec3 {
        let face_texels: usize = (0..sky_cubemap_mip_count())
            .map(|level| (SKY_IBL_FACE_TEXELS >> level) as usize)
            .map(|side| side * side)
            .sum();
        let offset = (face * face_texels + (row * SKY_IBL_FACE_TEXELS + column) as usize) * 8;
        let data = image.data.as_deref().expect("a baked cubemap carries texels");
        let channels: [f32; 3] = std::array::from_fn(|channel| {
            let pair = [data[offset + channel * 2], data[offset + channel * 2 + 1]];
            half::f16::from_le_bytes(pair).to_f32()
        });
        Vec3::from_array(channels)
    }

    #[test]
    fn the_cubemap_faces_point_down_six_distinct_axes() {
        let centres: Vec<Vec3> = (0..6).map(|face| cubemap_face_basis(face).0).collect();
        for (index, centre) in centres.iter().enumerate() {
            let reach = centre.abs().x + centre.abs().y + centre.abs().z;
            assert_eq!(reach, 1.0, "face {index} must look straight down an axis");
            assert!(
                centres.iter().skip(index + 1).all(|other| *other != *centre),
                "two faces share a view direction"
            );
        }
    }

    #[test]
    fn the_cubemap_faces_hold_a_right_handed_basis() {
        for face in 0..6 {
            let (centre, right, up) = cubemap_face_basis(face);
            assert_eq!(
                up.cross(right),
                centre,
                "face {face} would mirror the sky it samples"
            );
        }
    }

    #[test]
    fn the_cubemap_bakes_a_mip_chain_for_every_face() {
        let image = sky_cubemap(&SkySample::default());
        assert_eq!(
            image.texture_descriptor.mip_level_count,
            sky_cubemap_mip_count(),
            "the specular sampler reads roughness as a mip, so every level must exist"
        );
        let texels: u32 = (0..6)
            .map(|_| {
                (0..sky_cubemap_mip_count())
                    .map(|level| SKY_IBL_FACE_TEXELS >> level)
                    .map(|side| side * side)
                    .sum::<u32>()
            })
            .sum();
        assert_eq!(
            image.data.as_deref().expect("a baked cubemap carries texels").len(),
            texels as usize * 8
        );
    }

    #[test]
    fn the_bake_rebakes_only_when_the_sun_moves_a_step() {
        let near = Vec3::new(-0.35, 0.6, 0.25).normalize();
        let drift = (near + Vec3::X * 1.0e-3).normalize();
        assert_eq!(
            snapped(near),
            snapped(drift),
            "a hair of drift must not rebake the whole cubemap"
        );
        let step = (near + Vec3::X * 0.05).normalize();
        assert_ne!(snapped(near), snapped(step));
    }

    #[test]
    fn halving_a_face_preserves_its_mean_radiance() {
        let face: Vec<Vec3> = (0..16).map(|index| Vec3::splat(index as f32)).collect();
        let blurred = halve_face(&face);
        let mean = |face: &[Vec3]| face.iter().map(|v| v.x).sum::<f32>() / face.len() as f32;
        assert_eq!(blurred.len(), 4);
        assert!((mean(&face) - mean(&blurred)).abs() < 1.0e-5);
    }

    #[test]
    fn the_sky_cubemap_puts_zenith_overhead_and_horizon_all_round() {
        let sample = SkySample {
            zenith: Vec3::new(0.0, 0.0, 1.0),
            horizon: Vec3::new(1.0, 0.0, 0.0),
            sun_direction: Vec3::Y,
            sun_glow: Vec3::ZERO,
        };
        let image = sky_cubemap(&sample);
        let centre = SKY_IBL_FACE_TEXELS / 2;
        let overhead = cubemap_texel(&image, 2, centre, centre);
        assert!(
            overhead.z > 0.9,
            "the +Y face looks straight up, so it must read the zenith: {overhead}"
        );
        for side in [0usize, 1, 3, 4, 5] {
            let facing = cubemap_texel(&image, side, centre, centre);
            assert!(
                facing.x > 0.9,
                "face {side} faces the horizon, so it must read the horizon: {facing}"
            );
        }
    }

    #[test]
    fn the_sky_cubemap_burns_the_sun_into_its_own_face() {
        let sample = SkySample {
            zenith: Vec3::ZERO,
            horizon: Vec3::ZERO,
            sun_direction: -Vec3::Z,
            sun_glow: Vec3::splat(1.0),
        };
        let image = sky_cubemap(&sample);
        let centre = SKY_IBL_FACE_TEXELS / 2;
        let facing = cubemap_texel(&image, 5, centre, centre);
        let away = cubemap_texel(&image, 4, centre, centre);
        assert!(
            facing.x > 0.9,
            "the -Z face centre stares at the sun and must hold it: {facing}"
        );
        assert!(
            away.length() < 1.0e-3,
            "the face turned away from the sun stays dark: {away}"
        );
    }

    fn sky_power(source: &str, name: &str) -> f32 {
        let marker = format!("{name}: f32 = ");
        let start = source.find(&marker).expect("the sky shader declares it") + marker.len();
        source[start..]
            .split(';')
            .next()
            .unwrap()
            .trim()
            .parse()
            .unwrap()
    }

    #[test]
    fn the_environment_map_reuses_the_sky_shaders_powers() {
        let sky = include_str!("../../../crates/bevy_shader_kit/src/shaders/sky/sky.wesl");
        assert_eq!(
            sky_power(sky, "SKY_GRADIENT_POWER"),
            SKY_GRADIENT_POWER,
            "the mirrored sky gradient drifted from the shader that draws the sky"
        );
        assert_eq!(
            sky_power(sky, "SKY_SUN_POWER"),
            SKY_SUN_POWER,
            "the mirrored sun disc drifted from the shader that draws the sun"
        );
    }
}
