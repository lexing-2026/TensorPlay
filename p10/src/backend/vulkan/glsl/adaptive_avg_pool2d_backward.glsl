#version 450 core
// clang-format off
#define PRECISION ${PRECISION}
#define FORMAT ${FORMAT}
// clang-format on

layout(std430) buffer;

layout(set = 0, binding = 0, FORMAT) uniform PRECISION restrict writeonly image3D uOutput;
layout(set = 0, binding = 1) uniform PRECISION sampler3D uGradOut;
layout(set = 0, binding = 2) uniform PRECISION restrict Block {
  // (W, H, C, N) sizes of the input
  ivec4 in_sizes;
  // (W, H, C, N) sizes of the output the gradient arrived in
  ivec4 out_sizes;
  int c_depth; // ceil(C / 4)
}
uBlock;

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

/*
 * Adaptive 2D average pooling, read backwards: an input position collects the
 * gradient of every window that covers it, each window having already been
 * divided by its own area.  The windows partition the input when the extent
 * divides evenly and overlap by one position otherwise, so one position can
 * belong to more than one window.
 *
 * The windows covering a position follow from the same boundaries the forward
 * walk uses: window i spans [floor(i * I / O), ceil((i + 1) * I / O)).
 */
void main() {
  const ivec3 pos = ivec3(gl_GlobalInvocationID);

  if (pos.x >= uBlock.in_sizes.x || pos.y >= uBlock.in_sizes.y ||
      pos.z >= uBlock.in_sizes.w * uBlock.c_depth) {
    return;
  }

  const int in_h = uBlock.in_sizes.y;
  const int in_w = uBlock.in_sizes.x;
  const int out_h = uBlock.out_sizes.y;
  const int out_w = uBlock.out_sizes.x;

  if (out_h == 0 || out_w == 0) {
    imageStore(uOutput, pos, vec4(0.0f));
    return;
  }

  // Lowest window whose end reaches this position, and highest window whose
  // start does not pass it.
  int y_lo = clamp((pos.y * out_h) / in_h, 0, out_h - 1);
  int y_hi = clamp(((pos.y + 1) * out_h + in_h - 1) / in_h - 1, 0, out_h - 1);
  int x_lo = clamp((pos.x * out_w) / in_w, 0, out_w - 1);
  int x_hi = clamp(((pos.x + 1) * out_w + in_w - 1) / in_w - 1, 0, out_w - 1);

  vec4 acc = vec4(0.0f);
  for (int oy = y_lo; oy <= y_hi; ++oy) {
    const int y0 = (oy * in_h) / out_h;
    const int y1 = ((oy + 1) * in_h + out_h - 1) / out_h;
    if (pos.y < y0 || pos.y >= y1) {
      continue;
    }
    for (int ox = x_lo; ox <= x_hi; ++ox) {
      const int x0 = (ox * in_w) / out_w;
      const int x1 = ((ox + 1) * in_w + out_w - 1) / out_w;
      if (pos.x < x0 || pos.x >= x1) {
        continue;
      }
      const float area = float(max((y1 - y0) * (x1 - x0), 1));
      acc += texelFetch(uGradOut, ivec3(ox, oy, pos.z), 0) / area;
    }
  }

  imageStore(uOutput, pos, acc);
}
