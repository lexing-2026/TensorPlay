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
layout(set = 0, binding = 3) uniform PRECISION restrict Block {
  // (W, H, C, N) sizes of the input
  ivec4 in_sizes;
  // (W, H, C, N) sizes of the output
  ivec4 out_sizes;
  ivec2 kernel;
  ivec2 stride;
  ivec2 padding;
  ivec2 dilation;
  int c_depth; // ceil(C / 4)
  int fill;
}
uBlock;

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

/*
 * 2D max pooling with a fixed window, stride and dilation, answering with the
 * winning value and the flat position it came from.  Positions outside the
 * tensor never win a window, so padding cannot dominate an all-negative one.
 * The winning positions go to a word payload and are widened to the index
 * type afterwards, because the sampled output holds single-precision lanes.
 *
 * A NaN always wins a window, so the walk keeps the last NaN it meets.
 */
void main() {
  const ivec3 pos = ivec3(gl_GlobalInvocationID);

  if (pos.x >= uBlock.out_sizes.x || pos.y >= uBlock.out_sizes.y ||
      pos.z >= uBlock.out_sizes.w * uBlock.c_depth) {
    return;
  }

  const int in_h = uBlock.in_sizes.y;
  const int in_w = uBlock.in_sizes.x;
  const int out_h = uBlock.out_sizes.y;
  const int out_w = uBlock.out_sizes.x;
  const int channels = uBlock.out_sizes.z;

  const int n = pos.z / uBlock.c_depth;
  const int c4 = pos.z - n * uBlock.c_depth;
  const ivec2 start =
      ivec2(pos.x, pos.y) * uBlock.stride - uBlock.padding;

  float best[4];
  int offsets[4];
  for (int i = 0; i < 4; ++i) {
    best[i] = -3.0e38;
    offsets[i] = -1;
  }
  for (int ky = 0; ky < uBlock.kernel.y; ++ky) {
    for (int kx = 0; kx < uBlock.kernel.x; ++kx) {
      const ivec2 in_pos = start + ivec2(kx, ky) * uBlock.dilation;
      const bool inside = all(greaterThanEqual(in_pos, ivec2(0))) &&
          in_pos.x < in_w && in_pos.y < in_h;
      if (!inside) {
        continue;
      }

      const vec4 v =
          texelFetch(uInput, ivec3(in_pos.x, in_pos.y, pos.z), 0);
      const int offset = in_pos.y * in_w + in_pos.x;
      for (int i = 0; i < 4; ++i) {
        if (v[i] > best[i] || isnan(v[i])) {
          best[i] = v[i];
          offsets[i] = offset;
        }
      }
    }
  }

  for (int i = 0; i < 4; ++i) {
    const int c = c4 * 4 + i;
    if (c >= channels) {
      break;
    }
    uIndex.data[((n * channels + c) * out_h + pos.y) * out_w + pos.x] =
        offsets[i];
  }

  imageStore(uOutput, pos, vec4(best[0], best[1], best[2], best[3]));
}
