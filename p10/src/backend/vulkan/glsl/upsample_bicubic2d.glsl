#version 450 core
// clang-format off
#define PRECISION ${PRECISION}
#define FORMAT ${FORMAT}
// clang-format on

layout(std430) buffer;

layout(set = 0, binding = 0, FORMAT) uniform PRECISION restrict writeonly image3D uOutput;
layout(set = 0, binding = 1) uniform PRECISION sampler3D uInput;
layout(set = 0, binding = 2) uniform PRECISION restrict Block {
  // (W, H, C, N) sizes of the input
  ivec4 in_sizes;
  // (W, H, C, N) sizes of the output
  ivec4 out_sizes;
  float rwidth; // source step per output column
  float rheight;
  int align_corners;
  int c_depth; // ceil(C / 4)
}
uBlock;

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

const float kCubicA = -0.75f;

// The two halves of the cubic convolution kernel: the first covers the taps
// between zero and one, the second the ones between one and two.
float cubic_near(float x) {
  return ((kCubicA + 2.0f) * x - (kCubicA + 3.0f)) * x * x + 1.0f;
}

float cubic_far(float x) {
  return ((kCubicA * x - 5.0f * kCubicA) * x + 8.0f * kCubicA) * x -
      4.0f * kCubicA;
}

// Weights of the four taps around a fractional position.
vec4 cubic_weights(float t) {
  const float x2 = 1.0f - t;
  return vec4(
      cubic_far(t + 1.0f), cubic_near(t), cubic_near(x2),
      cubic_far(x2 + 1.0f));
}

int clamp_axis(int v, int extent) {
  return clamp(v, 0, extent - 1);
}

/*
 * Bicubic 2D upsampling.  Every output position reads the four-by-four
 * neighborhood around its source coordinate, weights each row with the
 * horizontal cubic weights, then blends the four rows with the vertical ones.
 * The neighborhood is clamped to the tensor, so the taps past an edge repeat
 * the border element.  A texel carries four channels, so each fetch serves the
 * whole group at once.
 */
void main() {
  const ivec3 pos = ivec3(gl_GlobalInvocationID);

  if (pos.x >= uBlock.out_sizes.x || pos.y >= uBlock.out_sizes.y ||
      pos.z >= uBlock.out_sizes.w * uBlock.c_depth) {
    return;
  }

  const float real_x = uBlock.align_corners != 0
      ? uBlock.rwidth * float(pos.x)
      : uBlock.rwidth * (float(pos.x) + 0.5f) - 0.5f;
  const float real_y = uBlock.align_corners != 0
      ? uBlock.rheight * float(pos.y)
      : uBlock.rheight * (float(pos.y) + 0.5f) - 0.5f;

  const int in_x = int(floor(real_x));
  const int in_y = int(floor(real_y));
  const float tx = real_x - float(in_x);
  const float ty = real_y - float(in_y);

  const vec4 wx = cubic_weights(tx);
  const vec4 wy = cubic_weights(ty);

  const int x0 = clamp_axis(in_x - 1, uBlock.in_sizes.x);
  const int x1 = clamp_axis(in_x + 0, uBlock.in_sizes.x);
  const int x2 = clamp_axis(in_x + 1, uBlock.in_sizes.x);
  const int x3 = clamp_axis(in_x + 2, uBlock.in_sizes.x);

  vec4 rows[4];
  for (int k = 0; k < 4; ++k) {
    const int yy = clamp_axis(in_y - 1 + k, uBlock.in_sizes.y);
    const vec4 a = texelFetch(uInput, ivec3(x0, yy, pos.z), 0);
    const vec4 b = texelFetch(uInput, ivec3(x1, yy, pos.z), 0);
    const vec4 c = texelFetch(uInput, ivec3(x2, yy, pos.z), 0);
    const vec4 d = texelFetch(uInput, ivec3(x3, yy, pos.z), 0);
    rows[k] = a * wx.x + b * wx.y + c * wx.z + d * wx.w;
  }

  imageStore(
      uOutput, pos,
      rows[0] * wy.x + rows[1] * wy.y + rows[2] * wy.z + rows[3] * wy.w);
}
