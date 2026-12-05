// PreviewRgb24.cu uses the same unquantized Keys weights and strict division as the DPX projector.
fn raw_sample16(element: u32) -> u32 {
    return (source[element >> 1u] >> (16u * (element & 1u))) & 65535u;
}

fn raw_rgb16(pixel: u32) -> vec3<u32> {
    let element = 3u * pixel;
    return vec3<u32>(raw_sample16(element), raw_sample16(element + 1u), raw_sample16(element + 2u));
}

fn raw_preview_rgb(pixel: u32) -> vec3<u32> {
    let mode = params.packed;
    let columns = params.packing_matrix;
    if (mode == 3u) { return raw_rgb16(pixel) >> vec3<u32>(8u); }
    if (mode == 2u) {
        // reduceRawSensorRgb48. All qualified box sums fit in 32 bits.
        let rows = params.out_plane / columns;
        let x = pixel % columns;
        let y = pixel / columns;
        let left = x * params.width / columns;
        let right = (x + 1u) * params.width / columns;
        let top = y * params.height / rows;
        let bottom = (y + 1u) * params.height / rows;
        var sum = vec3<u32>(0u);
        for (var row = top; row < bottom; row++) {
            for (var col = left; col < right; col++) {
                sum += raw_rgb16(row * params.width + col);
            }
        }
        let count = (right - left) * (bottom - top);
        let average = (sum + vec3<u32>(count / 2u)) / vec3<u32>(count);
        return min(vec3<u32>(255u), (average + vec3<u32>(128u)) >> vec3<u32>(8u));
    }
    var position: vec3<f32>;
    if (mode == 1u) {
        let x = dpx_map[pixel % columns];
        // NaN columns are the black surround of the fisheye canvas.
        if ((bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u) { return vec3<u32>(0u); }
        position = vec3<f32>(x, dpx_map[columns + pixel / columns], 1.0);
    } else {
        position = vec3<f32>(dpx_map[3u * pixel], dpx_map[3u * pixel + 1u], dpx_map[3u * pixel + 2u]);
    }
    if (!(position.z > 0.0)) { return vec3<u32>(0u); }
    let x = exact(position.x - 0.5);
    let y = exact(position.y - 0.5);
    let first_x = i32(floor(exact(x - 1.0)));
    let first_y = i32(floor(exact(y - 1.0)));
    let wx = dpx_weights(exact(x - floor(x)));
    let wy = dpx_weights(exact(y - floor(y)));
    var total = 0.0;
    var sum = vec3<f32>(0.0);
    for (var row = 0; row < 4; row++) {
        let v = clamp(first_y + row, 0, i32(params.height) - 1);
        var index = u32(v) * params.width + u32(clamp(first_x, 0, i32(params.width) - 1));
        for (var col = 0; col < 4; col++) {
            let weight = exact(wy[row] * wx[col]);
            let rgb = vec3<f32>(raw_rgb16(index) >> vec3<u32>(8u));
            sum += vec3<f32>(exact(rgb.r * weight), exact(rgb.g * weight), exact(rgb.b * weight));
            total += weight;
            if (u32(first_x + col + 1) < params.width) { index++; }
        }
    }
    let normalized = vec3<f32>(divide(sum.r, total), divide(sum.g, total), divide(sum.b, total));
    return vec3<u32>(clamp(normalized, vec3<f32>(0.0), vec3<f32>(255.0)) * position.z);
}

@compute @workgroup_size(256)
fn project_raw_preview(@builtin(global_invocation_id) id: vec3<u32>) {
    let quad = id.y * params.row_stride + id.x;
    let first = quad * 4u;
    if (first >= params.out_plane) { return; }
    var codes: array<u32, 4>;
    for (var k = 0u; k < 4u && first + k < params.out_plane; k++) {
        let rgb = raw_preview_rgb(first + k);
        codes[k] = rgb.r | (rgb.g << 8u) | (rgb.b << 16u);
    }
    output[3u * quad] = codes[0] | (codes[1] << 24u);
    output[3u * quad + 1u] = (codes[1] >> 8u) | (codes[2] << 16u);
    output[3u * quad + 2u] = (codes[2] >> 16u) | (codes[3] << 8u);
}
