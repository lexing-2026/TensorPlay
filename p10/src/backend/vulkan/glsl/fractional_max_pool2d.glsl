#version 450 core
// clang-format off
#define PRECISION ${PRECISION}
#define FORMAT ${FORMAT}
// clang-format on

layout(std430) buffer;

layout(set = 0, binding = 0, FORMAT) uniform PRECISION restrict writeonly image3D uOutput;
layout(set = 0, binding = 1) uniform PRECISION sampler3D uInput;
// Winning flat position inside each input plane, one word per output element.
layout(set = 0, binding = 2) buffer IndexBuffer {
  int data[];
}
uIndex;
// One (width, height) sample pair per batch and channel.
layout(set = 0, binding = 3) buffer SampleBuffer {
  float data[];
}
uSamples;
layout(set = 0, binding = 4) uniform PRECISION restrict Block {
  // (W, H, C, N) sizes of the input
  ivec4 in_sizes;
  // (W, H, C, N) sizes of the output
  ivec4 out_sizes;
  ivec2 kernel;
  int c_depth; // ceil(C / 4)
  int fill;
}
uBlock;

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

float fetch_lane(sampler3D image, ivec3 coord, int lane) {
  const vec4 value = texelFetch(image, coord, 0);
  if (lane == 0) {
    return value.x;
  }
  if (lane == 1) {
    return value.y;
  }
  if (lane == 2) {
    return value.z;
  }
  return value.w;
}

/*
 * The step between neighbouring windows is the leftover input span spread over
 * the requested output positions, and the sample draws this plane's place
 * inside it.  Truncation toward zero matches the whole-number cast the walk
 * uses, and the last window is pinned to the end so the pool always covers the
 * input.
 */
int window_start(
    const int index,
    const float sample_value,
    const int in_dim,
    const int out_dim,
    const int pool) {
  if (out_dim <= 1 || index >= out_dim - 1) {
    return in_dim - pool;
  }
  const float alpha = float(in_dim - pool) / float(out_dim - 1);
  return int((float(index) + sample_value) * alpha) -
      int(sample_value * alpha);
}

/*
 * 2D fractional max pooling, answering with the winning value and the flat
 * position it came from.  The window origin moves per channel because each
 * one drew its own sample pair, so every lane reads its own texels.  A NaN
 * always wins a window, so the walk keeps the last NaN it meets; the recorded
 * position starts at the window origin, which is what the walk reports for a
 * window whose values all equal the identity.
 */
void main() {
  const ivec3 pos = ivec3(gl_GlobalInvocationID);

  if (pos.x >= uBlock.out_sizes.x || pos.y >= uBlock.out_sizes.y ||
      pos.z >= uBlock.out_sizes.w * uBlock.c_depth) {
    return;
  }

  const int in_h = uBlock.in_sizes.y;
  const int in_w = uBlock.in_sizes.x;
  const int channels = uBlock.out_sizes.z;

  const int n = pos.z / uBlock.c_depth;
  const int c4 = pos.z - n * uBlock.c_depth;

  const float identity = uintBitsToFloat(0xff800000u);
  float best[4];
  int offsets[4];
  int start_w[4];
  int start_h[4];
  for (int i = 0; i < 4; ++i) {
    const int c = c4 * 4 + i;
    best[i] = 0.0f;
    offsets[i] = -1;
    start_w[i] = 0;
    start_h[i] = 0;
    if (c >= channels) {
      continue;
    }
    const int base = (n * channels + c) * 2;
    start_w[i] = window_start(
        pos.x, uSamples.data[base], in_w, uBlock.out_sizes.x,
        uBlock.kernel.x);
    start_h[i] = window_start(
        pos.y, uSamples.data[base + 1], in_h, uBlock.out_sizes.y,
        uBlock.kernel.y);
    best[i] = identity;
    offsets[i] = start_h[i] * in_w + start_w[i];
  }

  for (int ky = 0; ky < uBlock.kernel.y; ++ky) {
    for (int kx = 0; kx < uBlock.kernel.x; ++kx) {
      const int y = ky;
      const int x = kx;
      for (int i = 0; i < 4; ++i) {
        if (c4 * 4 + i >= channels) {
          break;
        }
        const ivec2 in_pos = ivec2(start_w[i] + x, start_h[i] + y);
        const float v =
            fetch_lane(uInput, ivec3(in_pos.x, in_pos.y, pos.z), i);
        if (v > best[i] || isnan(v)) {
          best[i] = v;
          offsets[i] = in_pos.y * in_w + in_pos.x;
        }
      }
    }
  }

  for (int i = 0; i < 4; ++i) {
    const int c = c4 * 4 + i;
    if (c >= channels) {
      break;
    }
    uIndex.data[((n * channels + c) * uBlock.out_sizes.y + pos.y) *
                uBlock.out_sizes.x +
            pos.x] = offsets[i];
  }

  imageStore(uOutput, pos, vec4(best[0], best[1], best[2], best[3]));
}
