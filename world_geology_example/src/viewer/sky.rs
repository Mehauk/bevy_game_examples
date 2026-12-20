use bevy::{
    asset::RenderAssetUsages,
    camera::Exposure,
    light::Skybox,
    prelude::*,
    render::render_resource::{
        Extent3d, TextureDimension, TextureFormat, TextureViewDescriptor, TextureViewDimension,
    },
};
use bevy_shader_kit::math::{lerp, smoothstep};
use bevy_shader_kit::noise3d::noise_texel_value;

use example_harness::lighting::SUNLIGHT_DIRECTION;

use super::HORIZON_COLOR;

pub const SKY_FACE_TEXELS: u32 = 256;

const ZENITH: [f32; 3] = [0.14, 0.36, 0.74];
const SUN_TINT: [f32; 3] = [1.0, 0.93, 0.78];
const HAZE_BAND: f32 = 0.22;
const GRADIENT_CURVE: f32 = 0.7;
const SUN_GLOW_POWER: f32 = 6.0;
const SUN_GLOW_GAIN: f32 = 0.3;
const SUN_DISC_POWER: f32 = 1600.0;
const SUN_DISC_GAIN: f32 = 1.4;
const SUN_LIFT: f32 = 0.06;

const CLOUD_SEED: u64 = 0x5C10_8D1E_9F33_0A77;
const CLOUD_OCTAVES: usize = 5;
const CLOUD_FREQUENCY: f32 = 5.5;
const CLOUD_COVERAGE: f32 = 0.63;
const CLOUD_EDGE: f32 = 0.07;
const CLOUD_LIFT: f32 = 0.12;
const CLOUD_CORE: [f32; 3] = [0.60, 0.65, 0.72];
const CLOUD_RIM: [f32; 3] = [0.90, 0.91, 0.93];
const CLOUD_SCATTER_POWER: f32 = 5.0;
const CLOUD_SCATTER_GAIN: f32 = 0.25;
const CLOUD_WARP_CELLS: f32 = 1.6;
const CLOUD_WARP_REACH: f32 = 0.6;
const LATTICE_ORIGIN: i32 = 512;

const WARP_PROBES: [Vec3; 3] = [
    Vec3::new(17.0, 3.0, 29.0),
    Vec3::new(41.0, 23.0, 7.0),
    Vec3::new(13.0, 37.0, 19.0),
];

fn haze() -> [f32; 3] {
    let s = HORIZON_COLOR.to_srgba();
    [s.red, s.green, s.blue]
}

fn blend(from: [f32; 3], to: [f32; 3], t: f32) -> [f32; 3] {
    [
        from[0] + (to[0] - from[0]) * t,
        from[1] + (to[1] - from[1]) * t,
        from[2] + (to[2] - from[2]) * t,
    ]
}

pub fn sunward() -> Vec3 {
    -SUNLIGHT_DIRECTION.normalize()
}

pub fn sun_towards(direction: Vec3) -> f32 {
    direction.normalize().dot(sunward()).max(0.0)
}

fn sun_bloom(direction: Vec3) -> f32 {
    let towards = sun_towards(direction);
    let glow = towards.powf(SUN_GLOW_POWER) * SUN_GLOW_GAIN;
    let disc = towards.powf(SUN_DISC_POWER) * SUN_DISC_GAIN;
    (glow + disc) * smoothstep(0.0, SUN_LIFT, direction.y)
}

pub fn clear_sky(direction: Vec3) -> [f32; 3] {
    let lift = smoothstep(0.0, HAZE_BAND, direction.y).powf(GRADIENT_CURVE);
    let base = blend(haze(), ZENITH, lift);
    let bloom = sun_bloom(direction);
    [
        base[0] + bloom * SUN_TINT[0],
        base[1] + bloom * SUN_TINT[1],
        base[2] + bloom * SUN_TINT[2],
    ]
}

fn lattice(cell: IVec3) -> f32 {
    let texel = (cell + IVec3::splat(LATTICE_ORIGIN)).as_uvec3();
    (noise_texel_value(CLOUD_SEED, 0, 0, texel) + 1.0) * 0.5
}

fn cloud_noise(sample: Vec3) -> f32 {
    let origin = sample.floor();
    let base = IVec3::new(origin.x as i32, origin.y as i32, origin.z as i32);
    let t = (sample - origin).map(|v| v * v * (3.0 - 2.0 * v));
    let corner = |dx: i32, dy: i32, dz: i32| lattice(base + IVec3::new(dx, dy, dz));
    let low = lerp(
        lerp(corner(0, 0, 0), corner(1, 0, 0), t.x),
        lerp(corner(0, 1, 0), corner(1, 1, 0), t.x),
        t.y,
    );
    let high = lerp(
        lerp(corner(0, 0, 1), corner(1, 0, 1), t.x),
        lerp(corner(0, 1, 1), corner(1, 1, 1), t.x),
        t.y,
    );
    lerp(low, high, t.z)
}

fn cloud_warp(direction: Vec3) -> Vec3 {
    let probe = direction * CLOUD_WARP_CELLS;
    Vec3::new(
        cloud_noise(probe + WARP_PROBES[0]),
        cloud_noise(probe + WARP_PROBES[1]),
        cloud_noise(probe + WARP_PROBES[2]),
    ) * CLOUD_WARP_REACH
}

fn octave_offset(octave: usize) -> Vec3 {
    let probe = UVec3::new(11, 23, 47);
    Vec3::new(
        noise_texel_value(CLOUD_SEED, octave, 1, probe),
        noise_texel_value(CLOUD_SEED, octave, 2, probe),
        noise_texel_value(CLOUD_SEED, octave, 3, probe),
    ) * 0.5
}

fn cloud_density(direction: Vec3) -> f32 {
    let shape = direction * CLOUD_FREQUENCY + cloud_warp(direction);
    let mut sum = 0.0;
    let mut weight = 0.0;
    let mut amplitude = 1.0;
    let mut frequency = 1.0;
    for octave in 0..CLOUD_OCTAVES {
        sum += cloud_noise(shape * frequency + octave_offset(octave)) * amplitude;
        weight += amplitude;
        amplitude *= 0.5;
        frequency *= 2.0;
    }
    sum / weight
}

fn cloud_shape(direction: Vec3) -> (f32, f32) {
    let lift = smoothstep(0.0, CLOUD_LIFT, direction.y);
    if lift == 0.0 {
        return (0.0, 0.0);
    }
    let density = cloud_density(direction);
    let cover = smoothstep(
        CLOUD_COVERAGE - CLOUD_EDGE,
        CLOUD_COVERAGE + CLOUD_EDGE,
        density,
    ) * lift;
    (density, cover)
}

#[cfg(test)]
fn cloud_cover(direction: Vec3) -> f32 {
    cloud_shape(direction).1
}

fn cloud_body(density: f32, towards: f32) -> [f32; 3] {
    let thickness = smoothstep(
        CLOUD_COVERAGE - CLOUD_EDGE,
        CLOUD_COVERAGE + 2.0 * CLOUD_EDGE,
        density,
    );
    let scatter = towards.powf(CLOUD_SCATTER_POWER) * CLOUD_SCATTER_GAIN;
    let body = blend(CLOUD_RIM, CLOUD_CORE, thickness);
    [
        body[0] + scatter,
        body[1] + scatter * SUN_TINT[1],
        body[2] + scatter * SUN_TINT[2],
    ]
}

pub fn sky_rgb(direction: Vec3) -> [f32; 3] {
    let clear = clear_sky(direction);
    let (density, cover) = cloud_shape(direction);
    if cover == 0.0 {
        return clear;
    }
    let through = sun_bloom(direction) * cover;
    let body = blend(clear, cloud_body(density, sun_towards(direction)), cover);
    [
        body[0] + through * SUN_TINT[0],
        body[1] + through * SUN_TINT[1],
        body[2] + through * SUN_TINT[2],
    ]
}

fn face_direction(face: u32, x: u32, y: u32) -> Vec3 {
    let span = SKY_FACE_TEXELS as f32;
    let s = 2.0 * (x as f32 + 0.5) / span - 1.0;
    let t = 2.0 * (y as f32 + 0.5) / span - 1.0;
    let direction = match face {
        0 => Vec3::new(1.0, -t, s),
        1 => Vec3::new(-1.0, -t, -s),
        2 => Vec3::new(s, 1.0, -t),
        3 => Vec3::new(s, -1.0, t),
        4 => Vec3::new(s, -t, -1.0),
        _ => Vec3::new(-s, -t, 1.0),
    };
    direction.normalize()
}

pub fn sky_box(image: Handle<Image>) -> Skybox {
    Skybox {
        image: Some(image),
        brightness: 1.0 / Exposure::default().exposure(),
        rotation: Quat::IDENTITY,
    }
}

pub fn sky_cubemap() -> Image {
    let side = SKY_FACE_TEXELS;
    let mut data = Vec::with_capacity((side * side * 6 * 4) as usize);
    for face in 0..6 {
        for y in 0..side {
            for x in 0..side {
                for channel in sky_rgb(face_direction(face, x, y)) {
                    data.push((channel.clamp(0.0, 1.0) * 255.0).round() as u8);
                }
                data.push(255);
            }
        }
    }
    let mut image = Image::new(
        Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: 6,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        ..default()
    });
    image
}

#[cfg(test)]
mod tests {
    use super::*;

    fn luma(rgb: [f32; 3]) -> f32 {
        0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    }

    #[test]
    fn the_sky_meets_the_haze_at_the_horizon() {
        let fog = haze();
        for step in 0..64 {
            let angle = step as f32 * std::f32::consts::TAU / 64.0;
            let direction = Vec3::new(angle.cos(), 0.0, angle.sin());
            for (channel, expected) in sky_rgb(direction).into_iter().zip(fog) {
                assert!(
                    (channel - expected).abs() < 1e-6,
                    "terrain hazes to {fog:?} but the sky at {direction} shows {channel}"
                );
            }
        }
    }

    #[test]
    fn the_cube_is_six_faces_that_open_on_the_haze() {
        let image = sky_cubemap();
        let side = SKY_FACE_TEXELS as usize;
        let data = image.data.as_ref().expect("the sky is filled on the cpu");
        assert_eq!(data.len(), side * side * 6 * 4);
        assert_eq!(image.texture_descriptor.size.depth_or_array_layers, 6);
        assert_eq!(
            image
                .texture_view_descriptor
                .as_ref()
                .expect("a skybox view")
                .dimension,
            Some(TextureViewDimension::Cube),
            "bevy ignores a skybox whose view is not a cube"
        );
        let row = side / 2;
        let expected = haze();
        for face in [0, 1, 4, 5] {
            let at = (face * side * side + row * side) * 4;
            for channel in 0..3 {
                let byte = data[at + channel] as f32 / 255.0;
                assert!(
                    (byte - expected[channel]).abs() <= 2.0 / 255.0,
                    "face {face} opens on {byte} where the haze needs {}",
                    expected[channel],
                );
            }
        }
    }

    #[test]
    fn the_cube_faces_point_where_the_gpu_reads_them() {
        let centre = SKY_FACE_TEXELS / 2;
        let faces = [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, -Vec3::Z, Vec3::Z];
        for (face, axis) in faces.into_iter().enumerate() {
            let pointed = face_direction(face as u32, centre, centre);
            assert!(
                pointed.distance_squared(axis) < 1e-3,
                "face {face} looks at {pointed}, not {axis}: bevy samples the cube with a \
                 left handed z, so the faces are stored with z negated"
            );
        }
    }

    #[test]
    fn the_skybox_undoes_the_cameras_exposure() {
        let sky = sky_box(Handle::default());
        assert!(
            sky.brightness > 100.0,
            "a raw brightness of {} is multiplied by an exposure of about one in a thousand, \
             which renders the whole sky black",
            sky.brightness,
        );
        let landed = sky.brightness * Exposure::default().exposure();
        assert!(
            (landed - 1.0).abs() < 1e-4,
            "the horizon has to land on the value the clear colour used to, not {landed}"
        );
    }

    #[test]
    fn the_sky_deepens_away_from_the_haze() {
        let horizon = clear_sky(Vec3::X);
        let middle = clear_sky(Vec3::new(0.0, 0.7, 0.7));
        let zenith = clear_sky(Vec3::Y);
        assert!(
            luma(zenith) < luma(middle) && luma(middle) < luma(horizon),
            "a sky that stops getting darker reads as a flat sheet"
        );
        assert!(
            luma(horizon) - luma(zenith) > 0.2,
            "the gradient has to be far enough to notice"
        );
        assert!(
            zenith[2] - zenith[0] > horizon[2] - horizon[0],
            "the zenith must be bluer than the haze, not just darker"
        );
    }

    #[test]
    fn the_sun_sits_behind_the_light_that_lights_the_world() {
        assert!(
            SUNLIGHT_DIRECTION.y < 0.0,
            "a light that travels upward puts the sun under the world"
        );
        let lit = sky_rgb(sunward());
        let dark = sky_rgb(-sunward());
        assert!(
            lit[0] > dark[0] + 0.3,
            "the sun must be findable in the sky it lights by"
        );
        assert!(luma(lit) > 1.0, "the disc has to blow out, not grey over");
    }

    #[test]
    fn the_far_rim_never_meets_a_darker_sky() {
        let fog = haze();
        for step in 0..64 {
            let angle = step as f32 * std::f32::consts::TAU / 64.0;
            let direction = Vec3::new(angle.cos(), -0.4, angle.sin());
            for (channel, expected) in sky_rgb(direction).into_iter().zip(fog) {
                assert!(
                    (channel - expected).abs() < 1e-6,
                    "a hazed ridge seen from a height meets {channel} where it needs {expected}"
                );
            }
        }
    }

    #[test]
    fn the_sun_does_not_light_the_underside_of_the_world() {
        let sun = sunward();
        let under = Vec3::new(sun.x, -sun.y, sun.z).normalize();
        assert_eq!(
            sky_rgb(under),
            haze(),
            "the glow must stop dead at the horizon, or the ground glows from underneath"
        );
    }

    fn upper_hemisphere() -> Vec<Vec3> {
        let mut directions = Vec::new();
        for ring in 0..24 {
            let up = (ring as f32 + 0.5) / 24.0;
            let radius = (1.0 - up * up).max(0.0).sqrt();
            for step in 0..48 {
                let angle = step as f32 * std::f32::consts::TAU / 48.0;
                directions.push(Vec3::new(radius * angle.cos(), up, radius * angle.sin()));
            }
        }
        directions
    }

    #[test]
    fn the_clouds_stop_at_the_horizon() {
        for step in 0..48 {
            let angle = step as f32 * std::f32::consts::TAU / 48.0;
            for elevation in [0.0, -0.2, -0.7] {
                let direction = Vec3::new(angle.cos(), elevation, angle.sin());
                assert_eq!(
                    cloud_cover(direction),
                    0.0,
                    "a cloud at {direction} hangs over the haze the terrain fades into"
                );
            }
        }
    }

    #[test]
    fn the_clouds_cover_part_of_the_sky() {
        let sky = upper_hemisphere();
        let mean = sky.iter().map(|d| cloud_cover(*d)).sum::<f32>() / sky.len() as f32;
        assert!(
            (0.08..=0.7).contains(&mean),
            "cloud cover of {mean} is either an empty sky or a ceiling"
        );
    }

    #[test]
    fn a_thick_cloud_outshines_the_sky_behind_it() {
        let thickest = upper_hemisphere()
            .into_iter()
            .max_by(|a, b| cloud_cover(*a).total_cmp(&cloud_cover(*b)))
            .expect("an upper hemisphere to search");
        let cover = cloud_cover(thickest);
        assert!(
            cover > 0.9,
            "the densest cloud only covers {cover}, so nothing reads as a cloud"
        );
        let with = luma(sky_rgb(thickest));
        let without = luma(clear_sky(thickest));
        assert!(
            with > without + 0.05,
            "a solid cloud at {thickest} only lifted the sky from {without} to {with}"
        );
    }

    #[test]
    fn the_cloud_warp_bends_the_field_without_tearing_it() {
        let mut total = 0.0f32;
        let mut longest = 0.0f32;
        let samples = upper_hemisphere();
        for direction in &samples {
            let reach = cloud_warp(*direction).length();
            total += reach;
            longest = longest.max(reach);
        }
        let mean = total / samples.len() as f32;
        assert!(
            mean > 0.15,
            "a mean warp of {mean} leaves the clouds tied to the noise lattice axes, which streaks them"
        );
        assert!(
            longest <= CLOUD_WARP_REACH * 3.0f32.sqrt() + 1e-3,
            "a warp of {longest} can drag a sample past its own lattice cell and tear the field"
        );
    }

    #[test]
    fn the_clouds_glow_toward_the_sun() {
        let away = cloud_body(0.9, 0.0);
        let towards = cloud_body(0.9, 1.0);
        assert!(
            towards[0] > away[0] + 0.1,
            "clouds near the sun must warm, not stay the same grey"
        );
        assert!(
            towards[0] - towards[2] > away[0] - away[2],
            "forward scattering has to pull a sunlit cloud toward the sun's warmth"
        );
    }
}
