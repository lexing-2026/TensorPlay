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

const float kCubicA = -0.75f;

float cubic_near(float x) {
  return ((kCubicA + 2.0f) * x - (kCubicA + 3.0f)) * x * x + 1.0f;
}

float cubic_far(float x) {
  return ((kCubicA * x - 5.0f * kCubicA) * x + 8.0f * kCubicA) * x -
      4.0f * kCubicA;
}

vec4 cubic_weights(float t) {
  const float x2 = 1.0f - t;
  return vec4(
      cubic_far(t + 1.0f), cubic_near(t), cubic_near(x2),
      cubic_far(x2 + 1.0f));
}

int clamp_axis(int v, int extent) {
  return clamp(v, 0, extent - 1);
}

float source_index(float step, int dst) {
  return uBlock.align_corners != 0
      ? step * float(dst)
      : step * (float(dst) + 0.5f) - 0.5f;
}

/*
 * Half-open range of gradient positions whose four-tap neighborhood can reach
 * one answer position.  The taps cover the source positions in_x - 1 through
 * in_x + 2, so a source coordinate between own - 2 and own + 2 names a tap that
 * can land on own; the span is widened because a tap past an edge repeats the
 * border.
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
    lo = int(floor(float(own - 2) / step)) - 2;
    hi = int(ceil(float(own + 2) / step)) + 2;
  } else {
    lo = int(floor((float(own - 2) + 0.5f) / step - 0.5f)) - 2;
    hi = int(ceil((float(own + 2) + 0.5f) / step - 0.5f)) + 2;
  }
  lo = clamp(lo, 0, gout_extent - 1);
  hi = clamp(hi, 0, gout_extent - 1);
}

/*
 * Gradient of bicubic resampling.  A gradient position blends the four-by-four
 * neighborhood around its coordinate, so one answer position sums the cubic
 * weight of every candidate tap that lands on it.  A tap past an edge repeats
 * the border element, so several taps of one candidate can share an answer
 * position; their weights add before the fetched group is credited.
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
    const float real_y = source_index(uBlock.rheight, oy);
    const int in_y = int(floor(real_y));
    const vec4 wy = cubic_weights(real_y - float(in_y));
    const float wy_sum =
        (clamp_axis(in_y - 1, uBlock.in_sizes.y) == pos.y ? wy.x : 0.0f) +
        (clamp_axis(in_y + 0, uBlock.in_sizes.y) == pos.y ? wy.y : 0.0f) +
        (clamp_axis(in_y + 1, uBlock.in_sizes.y) == pos.y ? wy.z : 0.0f) +
        (clamp_axis(in_y + 2, uBlock.in_sizes.y) == pos.y ? wy.w : 0.0f);
    if (wy_sum == 0.0f) {
      continue;
    }
    for (int ox = x_lo; ox <= x_hi; ++ox) {
      const float real_x = source_index(uBlock.rwidth, ox);
      const int in_x = int(floor(real_x));
      const vec4 wx = cubic_weights(real_x - float(in_x));
      const float wx_sum =
          (clamp_axis(in_x - 1, uBlock.in_sizes.x) == pos.x ? wx.x : 0.0f) +
          (clamp_axis(in_x + 0, uBlock.in_sizes.x) == pos.x ? wx.y : 0.0f) +
          (clamp_axis(in_x + 1, uBlock.in_sizes.x) == pos.x ? wx.z : 0.0f) +
          (clamp_axis(in_x + 2, uBlock.in_sizes.x) == pos.x ? wx.w : 0.0f);
      if (wx_sum == 0.0f) {
        continue;
      }
      acc += (wy_sum * wx_sum) * texelFetch(uGrad, ivec3(ox, oy, pos.z), 0);
    }
  }

  imageStore(uOutput, pos, acc);
}
