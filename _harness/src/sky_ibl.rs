use bevy::asset::RenderAssetUsages;
use bevy::light::EnvironmentMapLight;
use bevy::prelude::*;
use bevy::render::render_resource::{
    Extent3d, TextureDimension, TextureFormat, TextureViewDescriptor, TextureViewDimension,
};
use bevy_shader_kit::{SkyAtmosphere, SkyMaterial};

const SKY_SUN_GLOW_PER_LUX: f32 = 1.0 / 10000.0;
pub const SKY_IBL_PER_LUX: f32 = 700.0 / 10000.0;
const SKY_IBL_FACE_TEXELS: u32 = 128;
const SKY_IBL_DIRECTION_STEPS: f32 = 64.0;
const SKY_GRADIENT_POWER: f32 = 0.45;
const SKY_SUN_POWER: f32 = 12.0;

#[derive(Clone, Copy, Default, PartialEq)]
pub struct SkySample {
    pub zenith: Vec3,
    pub horizon: Vec3,
    pub sun_direction: Vec3,
    pub sun_glow: Vec3,
}

impl SkySample {
    pub fn of(sky: &SkyAtmosphere) -> Self {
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

pub struct SkyIblPlugin;

impl Plugin for SkyIblPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<SkyIbIBake>()
            .add_systems(Update, sync_sky_sun);
    }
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

pub fn sky_cubemap(sample: &SkySample) -> Image {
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

#[cfg(test)]
mod tests {
    use super::*;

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
