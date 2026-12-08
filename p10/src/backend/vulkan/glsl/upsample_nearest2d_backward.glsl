#version 450 core
// clang-format off
#define PRECISION ${PRECISION}
#define FORMAT ${FORMAT}
// clang-format on

layout(std430) buffer;

layout(set = 0, binding = 0, FORMAT) uniform PRECISION restrict writeonly image3D uOutput;
layout(set = 0, binding = 1) uniform PRECISION sampler3D uGrad;
layout(set = 0, binding = 2) uniform PRECISION restrict Block {
  // (W, H, C, N) sizes of the answer, the operand the forward pass read
  ivec4 in_sizes;
  // (W, H, C, N) sizes of the gradient the forward pass produced
  ivec4 gout_sizes;
  // Positions of the gradient covered by one answer position.  The plain
  // form walks them directly; the centered form instead inverts the forward
  // source index, so its block carries the forward step.
  float rwidth;
  float rheight;
  int centered;
  int c_depth; // ceil(C / 4)
}
uBlock;

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

// Forward source index of the centered form: the window is centered on the
// source pixel, so the step is applied to the half-offset position.
int centered_source(int dst, float step, int extent) {
  return min(int(floor(step * (float(dst) + 0.5f))), extent - 1);
}

// First gradient position whose centered source index reaches target.  The
// sequence never decreases, so a binary search names the preimage bounds.
int centered_lower(int target, float step, int gout_extent, int own_extent) {
  int lo = 0;
  int hi = gout_extent;
  while (lo < hi) {
    const int mid = (lo + hi) / 2;
    if (centered_source(mid, step, own_extent) < target) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

/*
 * Gradient of nearest resampling.  Every answer position gathers the run of
 * gradient positions that named it, so the walk never writes a position twice.
 * The plain form maps an answer position to the half-open range of positions
 * whose rounded source falls on it; the centered form inverts its forward
 * index instead, which shifts the window by half a source pixel.
 */
void main() {
  const ivec3 pos = ivec3(gl_GlobalInvocationID);

  if (pos.x >= uBlock.in_sizes.x || pos.y >= uBlock.in_sizes.y ||
      pos.z >= uBlock.in_sizes.w * uBlock.c_depth) {
    return;
  }

  int x_lo;
  int x_hi;
  int y_lo;
  int y_hi;
  if (uBlock.centered != 0) {
    x_lo = centered_lower(pos.x, uBlock.rwidth, uBlock.gout_sizes.x,
                          uBlock.in_sizes.x);
    x_hi = centered_lower(pos.x + 1, uBlock.rwidth, uBlock.gout_sizes.x,
                          uBlock.in_sizes.x);
    y_lo = centered_lower(pos.y, uBlock.rheight, uBlock.gout_sizes.y,
                          uBlock.in_sizes.y);
    y_hi = centered_lower(pos.y + 1, uBlock.rheight, uBlock.gout_sizes.y,
                          uBlock.in_sizes.y);
  } else {
    x_lo = min(int(ceil(float(pos.x) * uBlock.rwidth)), uBlock.gout_sizes.x);
    x_hi =
        min(int(ceil(float(pos.x + 1) * uBlock.rwidth)), uBlock.gout_sizes.x);
    y_lo = min(int(ceil(float(pos.y) * uBlock.rheight)), uBlock.gout_sizes.y);
    y_hi = min(
        int(ceil(float(pos.y + 1) * uBlock.rheight)), uBlock.gout_sizes.y);
  }

  vec4 acc = vec4(0.0f);
  for (int y = y_lo; y < y_hi; ++y) {
    for (int x = x_lo; x < x_hi; ++x) {
      acc += texelFetch(uGrad, ivec3(x, y, pos.z), 0);
    }
  }

  imageStore(uOutput, pos, acc);
}
