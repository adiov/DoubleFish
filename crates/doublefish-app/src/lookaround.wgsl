// The preview renderer supplies one 180° equirectangular square per eye, including
// for 360° exports, whose rear hemisphere is padded with black.
struct View {
    // Camera right, up and forward in scene coordinates, followed by eye packing.
    right: vec4<f32>,
    up: vec4<f32>,
    forward: vec4<f32>,
}

@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var linear_sampler: sampler;
@group(0) @binding(2) var<uniform> view: View;

struct Vertex {
    @builtin(position) position: vec4<f32>,
    @location(0) screen: vec2<f32>,
}

@vertex
fn vertex(@builtin(vertex_index) index: u32) -> Vertex {
    let points = array(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    let p = points[index];
    return Vertex(vec4(p, 0.0, 1.0), p);
}

fn project(screen: vec2<f32>) -> vec4<f32> {
    let ray = normalize(view.forward.xyz + screen.x * view.right.xyz + screen.y * view.up.xyz);
    if ray.z < 0.0 {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }

    let pi = 3.141592653589793;
    let longitude = atan2(ray.x, max(ray.z, 1e-8));
    let latitude = asin(clamp(ray.y, -1.0, 1.0));
    let u = (0.5 + longitude / pi) * view.right.w + view.up.w;
    let v = 0.5 - latitude / pi;
    // Half-texel inset prevents linear filtering across the boundary between eyes.
    let half_texel = vec2(0.5) / vec2<f32>(textureDimensions(frame));
    let lo = vec2(view.up.w, 0.0) + half_texel;
    let hi = vec2(view.up.w + view.right.w, 1.0) - half_texel;
    return textureSampleLevel(frame, linear_sampler, clamp(vec2(u, v), lo, hi), 0.0);
}

@fragment
fn fragment(in: Vertex) -> @location(0) vec4<f32> {
    return project(in.screen);
}

// The egui frame texture holds display-encoded RGB. A surface with sRGB conversion
// needs linear values here in order to reproduce the original preview brightness.
@fragment
fn fragment_srgb(in: Vertex) -> @location(0) vec4<f32> {
    let c = project(in.screen).rgb;
    let linear = select(pow((c + 0.055) / 1.055, vec3(2.4)), c / 12.92, c <= vec3(0.04045));
    return vec4(linear, 1.0);
}
