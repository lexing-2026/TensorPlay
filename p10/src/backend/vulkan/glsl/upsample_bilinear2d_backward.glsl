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
  float rwidth; // source step per gradient column
  float rheight;
  int align_corners;
  int c_depth; // ceil(C / 4)
}
uBlock;

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

float source_index(float step, int dst) {
  return uBlock.align_corners != 0
      ? step * float(dst)
      : max(step * (float(dst) + 0.5f) - 0.5f, 0.0f);
}

/*
 * Half-open range of gradient positions whose bilinear footprint can touch one
 * answer position.  The footprint spans one source unit on either side, so the
 * inverse mapping of that span names the candidates; the range is widened by a
 * position and clamped because the low edge of the half-pixel form saturates
 * at zero.  A degenerate step (a single gradient position) collapses onto it.
 */
void candidate_range(
    int own,
    float step,
    int gout_extent,
    out int lo,
    out int hi) {
  if (step <= 0.0f) {
    lo = 0;
    hi = gout_extent - 1;
    return;
  }
  if (uBlock.align_corners != 0) {
    lo = int(floor(float(own - 1) / step)) - 1;
    hi = int(ceil(float(own + 1) / step)) + 1;
  } else {
    lo = int(floor((float(own) - 0.5f) / step - 0.5f)) - 1;
    hi = int(ceil((float(own) + 1.5f) / step - 0.5f)) + 1;
  }
  lo = clamp(lo, 0, gout_extent - 1);
  hi = clamp(hi, 0, gout_extent - 1);
}

/*
 * Gradient of bilinear resampling.  A gradient position spreads over the four
 * source positions around its coordinate with the fractional weights, so one
 * answer position gathers every candidate footprint that names it.  A texel
 * carries four channels, and the spatial weight is the same for all of them,
 * so one fetch serves the whole group.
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
  candidate_range(
      pos.x, uBlock.rwidth, uBlock.gout_sizes.x, x_lo, x_hi);
  candidate_range(
      pos.y, uBlock.rheight, uBlock.gout_sizes.y, y_lo, y_hi);

  vec4 acc = vec4(0.0f);
  for (int oy = y_lo; oy <= y_hi; ++oy) {
    const float sy = source_index(uBlock.rheight, oy);
    const int y0 = int(sy);
    const int y1 = min(y0 + 1, uBlock.in_sizes.y - 1);
    const float fy = sy - float(y0);
    const float wy = (pos.y == y0 ? 1.0f - fy : 0.0f) +
        (pos.y == y1 ? fy : 0.0f);
    if (wy == 0.0f) {
      continue;
    }
    for (int ox = x_lo; ox <= x_hi; ++ox) {
      const float sx = source_index(uBlock.rwidth, ox);
      const int x0 = int(sx);
      const int x1 = min(x0 + 1, uBlock.in_sizes.x - 1);
      const float fx = sx - float(x0);
      const float wx = (pos.x == x0 ? 1.0f - fx : 0.0f) +
          (pos.x == x1 ? fx : 0.0f);
      if (wx == 0.0f) {
        continue;
      }
      acc += (wy * wx) * texelFetch(uGrad, ivec3(ox, oy, pos.z), 0);
    }
  }

  imageStore(uOutput, pos, acc);
}
