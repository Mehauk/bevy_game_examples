use bevy::prelude::*;
use bevy_splines::{SplineChannel, SplineSpatialIndex};
use world_water::{
    ObstacleField, ObstacleShape, PlacedObstacle, ROCK_INLAND_TIDE, ROCK_SEA_TIDE, RockWetMaterial,
    SeaBed, WaterObstacle, bake_obstacle_field, obstacle_spec, rock_wet_from,
};

use crate::{
    RIVER_BANK_SHOULDER, RIVER_BED_DEPTH, RiverRoute, SEA_LEVEL, Staircase, river_plunge,
    river_width_channel,
};

pub const OBSTACLE_CELL: f32 = 0.5;
pub const COAST_SPLASH_REACH: f32 = 1.2;
pub const CALM_SPLASH_REACH: f32 = 0.4;
pub const MIN_ROCK_SCALE: f32 = 0.3;
pub const MAX_ROCK_SCALE: f32 = 3.0;

#[derive(Debug)]
pub struct RockAsset {
    pub path: &'static str,
    pub width: f32,
    pub height: f32,
    pub depth: f32,
}

const LEDGE: usize = 0;
const SLAB: usize = 1;
const FACET: usize = 2;
const CLUSTER: usize = 3;
const EGG: usize = 4;

pub const ROCK_ASSETS: [RockAsset; 5] = [
    RockAsset {
        path: "environment/rocks/coast_rocks_05/coast_rocks_05_1k.gltf",
        width: 4.04,
        height: 1.33,
        depth: 3.75,
    },
    RockAsset {
        path: "environment/rocks/namaqualand_boulder_02/namaqualand_boulder_02_1k.gltf",
        width: 2.53,
        height: 0.88,
        depth: 1.23,
    },
    RockAsset {
        path: "environment/rocks/namaqualand_boulder_03/namaqualand_boulder_03_1k.gltf",
        width: 2.41,
        height: 1.47,
        depth: 3.07,
    },
    RockAsset {
        path: "environment/rocks/rock_moss_set_02/rock_moss_set_02_1k.gltf",
        width: 8.28,
        height: 1.37,
        depth: 3.41,
    },
    RockAsset {
        path: "environment/rocks/boulder_01/boulder_01_1k.gltf",
        width: 1.27,
        height: 1.0,
        depth: 1.83,
    },
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RockSeat {
    Ground,
    Crown(f32),
    Embedded(f32),
}

#[derive(Clone, Copy, Debug)]
pub struct RockProp {
    pub asset: usize,
    pub at: Vec2,
    pub yaw: f32,
    pub scale: f32,
    pub seat: RockSeat,
    pub splash_reach: f32,
}

const fn rock(
    asset: usize,
    x: f32,
    z: f32,
    yaw: f32,
    scale: f32,
    seat: RockSeat,
    splash_reach: f32,
) -> RockProp {
    RockProp {
        asset,
        at: Vec2::new(x, z),
        yaw,
        scale,
        seat,
        splash_reach,
    }
}

const fn skerry(asset: usize, x: f32, z: f32, yaw: f32, crown: f32) -> RockProp {
    rock(
        asset,
        x,
        z,
        yaw,
        1.0,
        RockSeat::Crown(crown),
        COAST_SPLASH_REACH,
    )
}

const fn rapid(asset: usize, x: f32, z: f32, yaw: f32, scale: f32) -> RockProp {
    rock(
        asset,
        x,
        z,
        yaw,
        scale,
        RockSeat::Ground,
        CALM_SPLASH_REACH,
    )
}

const fn chute(asset: usize, x: f32, z: f32, yaw: f32, scale: f32, base: f32) -> RockProp {
    rock(
        asset,
        x,
        z,
        yaw,
        scale,
        RockSeat::Embedded(base),
        CALM_SPLASH_REACH,
    )
}

const fn pool(asset: usize, x: f32, z: f32, yaw: f32, crown: f32) -> RockProp {
    skerry(asset, x, z, yaw, crown)
}

pub fn rock_plan() -> Vec<RockProp> {
    vec![
        skerry(LEDGE, 150.0, -95.0, 0.6, 0.8),
        skerry(FACET, 157.0, -62.0, 2.1, 0.6),
        skerry(FACET, 146.0, -30.0, 4.4, 1.1),
        skerry(LEDGE, 152.0, 6.0, 1.1, 0.5),
        skerry(FACET, 148.0, 44.0, 3.2, 0.7),
        skerry(FACET, 145.0, 66.0, 4.1, 0.4),
        skerry(FACET, 155.0, 78.0, 5.4, 0.6),
        skerry(FACET, 154.0, -102.0, 0.9, 0.4),
        skerry(LEDGE, 212.0, -40.0, 2.4, 1.0),
        skerry(FACET, 224.0, 10.0, 0.9, 1.2),
        skerry(FACET, 216.0, 55.0, 4.9, 0.9),
        rapid(EGG, 40.0, -21.0, 0.8, 0.9),
        rapid(EGG, 60.0, -36.0, 2.2, 1.1),
        rapid(FACET, 72.0, -46.0, 5.0, 0.6),
        rapid(EGG, 85.0, -56.0, 1.4, 0.9),
        rapid(EGG, 120.0, -86.0, 3.0, 1.0),
        rapid(SLAB, 140.0, -103.0, 0.2, 1.4),
        chute(SLAB, 96.0, -66.0, 1.9, 1.0, 6.4),
        chute(FACET, 99.0, -68.5, 4.6, 0.8, 3.6),
        chute(EGG, 100.5, -70.0, 2.9, 0.7, 2.6),
        pool(CLUSTER, 106.5, -74.5, 0.7, 2.4),
        pool(EGG, 98.5, -73.5, 5.2, 2.3),
        pool(FACET, 105.0, -67.5, 2.5, 2.5),
    ]
}

#[derive(Clone, Copy, Debug)]
pub struct PlacedRock {
    pub asset: &'static RockAsset,
    #[allow(dead_code)]
    pub seat: RockSeat,
    pub base: f32,
    pub center: Vec3,
    pub scale: f32,
    pub yaw: f32,
    pub still_level: f32,
    pub tide_gain: f32,
    pub splash_reach: f32,
    pub obstacle: PlacedObstacle,
}

#[allow(dead_code)]
impl PlacedRock {
    pub fn crown(&self) -> f32 {
        self.center.y + self.obstacle.obstacle.half_height
    }

    pub fn footprint(&self, at: Vec2) -> f32 {
        self.obstacle.footprint(at).distance
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RiverHit {
    pub surface: f32,
    pub bed: f32,
}

pub struct RiverSurface {
    index: SplineSpatialIndex,
    width: SplineChannel<f32>,
    plunge: Vec4,
    outlet: f32,
}

impl RiverSurface {
    pub fn new(river: &RiverRoute) -> Self {
        let index = SplineSpatialIndex::new(&river.0);
        let plunge = river_plunge();
        let outlet = index.closest_point_xz(plunge.xy()).closest_point.y;
        Self {
            index,
            width: river_width_channel(1.0),
            plunge,
            outlet,
        }
    }

    pub fn hit_at(&self, staircase: &Staircase, at: Vec2) -> Option<RiverHit> {
        let hit = self.index.closest_point_xz(at);
        let reach = self.width.sample(hit.u) * 0.5 + RIVER_BANK_SHOULDER;
        if hit.distance_xz > reach {
            return None;
        }
        let slope = 1.0 - (hit.distance_xz / reach).clamp(0.0, 1.0).powi(2);
        let carve = hit.closest_point.y - RIVER_BED_DEPTH * slope;
        let rim = hit.closest_point.y;
        let pool = (at.distance(self.plunge.xy()) / self.plunge.w).clamp(0.0, 1.0);
        let bowl = self.plunge.z + (rim - self.plunge.z) * pool * pool;
        let bed = carve
            .min(bowl)
            .max(staircase.ground_height(at.x, at.y))
            .min(rim);
        let in_pool = at.distance(self.plunge.xy()) <= self.plunge.w;
        let surface = if in_pool && bed <= self.outlet {
            self.outlet
        } else {
            rim
        };
        Some(RiverHit { surface, bed })
    }
}

pub fn place_rocks(staircase: &Staircase, river: &RiverRoute) -> Vec<PlacedRock> {
    let river_surface = RiverSurface::new(river);
    rock_plan()
        .into_iter()
        .map(|prop| {
            let asset = &ROCK_ASSETS[prop.asset];
            let in_river = river_surface.hit_at(staircase, prop.at);
            let ground = in_river
                .map(|hit| hit.bed)
                .unwrap_or_else(|| staircase.ground_height(prop.at.x, prop.at.y));
            let (base, scale) = match prop.seat {
                RockSeat::Ground => (ground, prop.scale),
                RockSeat::Embedded(at) => (at, prop.scale),
                RockSeat::Crown(crown) => (
                    ground,
                    ((crown - ground) / asset.height).clamp(MIN_ROCK_SCALE, MAX_ROCK_SCALE),
                ),
            };
            let height = asset.height * scale;
            let center = vec3(prop.at.x, base + height * 0.5, prop.at.y);
            let radii = vec3(
                0.5 * asset.width * scale,
                0.5 * height,
                0.5 * asset.depth * scale,
            );
            let obstacle = PlacedObstacle {
                center,
                obstacle: WaterObstacle {
                    radius: radii.x.max(radii.z),
                    half_height: radii.y,
                    shape: ObstacleShape::Ellipsoid { radii },
                },
            };
            let crown = base + height;
            let still_level = in_river.map(|hit| hit.surface).unwrap_or(SEA_LEVEL);
            PlacedRock {
                asset,
                seat: prop.seat,
                base,
                center,
                scale,
                yaw: prop.yaw,
                still_level: match prop.seat {
                    RockSeat::Embedded(_) => still_level.max(crown),
                    _ => still_level,
                },
                tide_gain: if in_river.is_some() {
                    ROCK_INLAND_TIDE
                } else {
                    ROCK_SEA_TIDE
                },
                splash_reach: prop.splash_reach,
                obstacle,
            }
        })
        .collect()
}

pub fn bake_rock_field(rocks: &[PlacedRock]) -> ObstacleField {
    let obstacles: Vec<PlacedObstacle> = rocks.iter().map(|rock| rock.obstacle).collect();
    bake_obstacle_field(&obstacles, obstacle_spec(&obstacles, OBSTACLE_CELL))
}

#[derive(Resource)]
pub struct RockField(pub Vec<PlacedRock>);

#[derive(Component)]
pub struct RockPropRoot;

#[derive(Component)]
pub struct RockWetLine {
    pub still_level: f32,
    pub tide_gain: f32,
    pub splash_reach: f32,
}

pub fn spawn_rock_props(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    rocks: Res<RockField>,
) {
    for rock in &rocks.0 {
        commands.spawn((
            RockPropRoot,
            RockWetLine {
                still_level: rock.still_level,
                tide_gain: rock.tide_gain,
                splash_reach: rock.splash_reach,
            },
            rock.obstacle.obstacle,
            WorldAssetRoot(
                asset_server.load(GltfAssetLabel::Scene(0).from_asset(rock.asset.path)),
            ),
            Visibility::default(),
            Name::new(format!("Rock {}", rock.asset.path)),
            Transform::from_xyz(rock.center.x, rock.base, rock.center.z)
                .with_rotation(Quat::from_rotation_y(rock.yaw))
                .with_scale(Vec3::splat(rock.scale)),
        ));
    }
}

pub fn wet_rock_models(
    mut commands: Commands,
    roots: Query<(&Children, &RockWetLine), With<RockPropRoot>>,
    mut models: Query<(Entity, &MeshMaterial3d<StandardMaterial>)>,
    standard: Res<Assets<StandardMaterial>>,
    mut wet: ResMut<Assets<RockWetMaterial>>,
) {
    for (children, line) in &roots {
        let mut shared: Option<Handle<RockWetMaterial>> = None;
        for child in children.iter() {
            let Ok((entity, base)) = models.get_mut(child) else {
                continue;
            };
            let Some(material) = standard.get(base) else {
                continue;
            };
            let handle = shared
                .get_or_insert_with(|| {
                    wet.add(rock_wet_from(
                        material,
                        line.still_level,
                        line.tide_gain,
                        line.splash_reach,
                    ))
                })
                .clone();
            commands.entity(entity).remove::<MeshMaterial3d<StandardMaterial>>();
            commands.entity(entity).insert(MeshMaterial3d(handle));
        }
    }
}
