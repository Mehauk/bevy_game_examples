import bevy_pbr::render::forward_io::{VertexOutput, FragmentOutput};
import bevy_pbr::render::pbr_fragment::pbr_input_from_standard_material;
import bevy_pbr::render::pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing};
import world_water::shaders::water::flood::flood_depth_at;
import world_water::shaders::water::terrain::terrain_height_at;
import world_water::shaders::water::wetness::{wetness_at, apply_wet_pbr};

struct TerrainWet {
    water_height: f32,
    wetness_height: f32,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(121)
var<uniform> wet: TerrainWet;

const WET_FEATHER: f32 = 0.35;
const SAND_HEIGHT: f32 = 3.0;
const SAND_BAND: f32 = 2.5;
const SAND_ALBEDO: vec3<f32> = vec3<f32>(0.76, 0.68, 0.50);

@fragment
fn fragment(in: VertexOutput) -> FragmentOutput {
    var out: FragmentOutput;
    var pbr_input = pbr_input_from_standard_material(in, true);
    let ground = terrain_height_at(pbr_input.world_position.xz);
    let wetness = wetness_at(
        ground,
        flood_depth_at(pbr_input.world_position.xz),
        wet.water_height,
        wet.wetness_height,
        WET_FEATHER,
    );
    let sand = 1.0 - smoothstep(SAND_HEIGHT, SAND_HEIGHT + SAND_BAND, ground);
    pbr_input.material.base_color = vec4<f32>(
        mix(pbr_input.material.base_color.rgb, SAND_ALBEDO, sand),
        pbr_input.material.base_color.a,
    );
    let wet_pbr = apply_wet_pbr(
        pbr_input.material.base_color,
        pbr_input.material.perceptual_roughness,
        pbr_input.material.reflectance,
        wetness,
    );
    pbr_input.material.base_color = wet_pbr.base_color;
    pbr_input.material.perceptual_roughness = wet_pbr.perceptual_roughness;
    pbr_input.material.reflectance = wet_pbr.reflectance;
    out.color = apply_pbr_lighting(pbr_input);
    out.color = main_pass_post_lighting_processing(pbr_input, out.color);
    return out;
}
