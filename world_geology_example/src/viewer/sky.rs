use bevy::{
    asset::RenderAssetUsages,
    camera::Exposure,
    light::Skybox,
    prelude::*,
    render::render_resource::{
        Extent3d, TextureDimension, TextureFormat, TextureViewDescriptor, TextureViewDimension,
    },
};
use bevy_shader_kit::math::smoothstep;

use super::{HORIZON_COLOR, SUNLIGHT_DIRECTION};

pub const SKY_FACE_TEXELS: u32 = 128;

const ZENITH: [f32; 3] = [0.14, 0.36, 0.74];
const SUN_TINT: [f32; 3] = [1.0, 0.93, 0.78];
const HAZE_BAND: f32 = 0.22;
const GRADIENT_CURVE: f32 = 0.7;
const SUN_GLOW_POWER: f32 = 6.0;
const SUN_GLOW_GAIN: f32 = 0.3;
const SUN_DISC_POWER: f32 = 900.0;
const SUN_DISC_GAIN: f32 = 1.2;
const SUN_LIFT: f32 = 0.06;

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

pub fn sky_rgb(direction: Vec3) -> [f32; 3] {
    let up = direction.y;
    let lift = smoothstep(0.0, HAZE_BAND, up).powf(GRADIENT_CURVE);
    let base = blend(haze(), ZENITH, lift);
    let towards = direction.normalize().dot(sunward()).max(0.0);
    let glow = towards.powf(SUN_GLOW_POWER) * SUN_GLOW_GAIN;
    let disc = towards.powf(SUN_DISC_POWER) * SUN_DISC_GAIN;
    let bloom = (glow + disc) * smoothstep(0.0, SUN_LIFT, up);
    [
        base[0] + bloom * SUN_TINT[0],
        base[1] + bloom * SUN_TINT[1],
        base[2] + bloom * SUN_TINT[2],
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
        let horizon = sky_rgb(Vec3::X);
        let middle = sky_rgb(Vec3::new(0.0, 0.7, 0.7));
        let zenith = sky_rgb(Vec3::Y);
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
}
