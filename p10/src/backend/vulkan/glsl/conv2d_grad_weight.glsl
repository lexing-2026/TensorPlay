#version 450 core
// clang-format off
#define PRECISION ${PRECISION}
#define FORMAT ${FORMAT}
// clang-format on

layout(std430) buffer;

layout(set = 0, binding = 0, FORMAT) uniform PRECISION restrict writeonly image3D uOutput;
layout(set = 0, binding = 1) uniform PRECISION sampler3D uGradOut;
layout(set = 0, binding = 2) uniform PRECISION sampler3D uInput;
layout(set = 0, binding = 3) uniform PRECISION restrict Block {
  // (OW, OH, O, N) sizes of the gradient the forward pass produced
  ivec4 gout_sizes;
  // (W, H, C, N) sizes of the operand the forward pass read
  ivec4 in_sizes;
  // (KW, KH, C/g, O) sizes of the weight
  ivec4 weight_sizes;
  ivec2 stride;
  ivec2 padding;
  ivec2 dilation;
  int gout_c_depth;   // ceil(O / 4)
  int in_c_depth;     // ceil(C / 4)
  int weight_c_depth; // ceil(C / g / 4)
  int groups;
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
 * Gradient of the weight of a 2D correlation.  A weight element sums the
 * gradient over every position whose receptive field reaches it:
 *
 *   dw[o][c][ky][kx] = sum_{n,oy,ox} gout[n][o][oy][ox]
 *                                  * in[n][c][oy*s - p + ky*d][ox*s - p + kx*d]
 *
 * One invocation answers the four channels of one (o, ky, kx) texel, so the
 * incoming gradient is one scalar per position shared by those four lanes.
 * Grouping only bounds which input channels the output channel reads, and a
 * channel inside the packed texel need not line up with the weight's own
 * packed lanes, so every lane picks its own component.
 */
void main() {
  const ivec3 pos = ivec3(gl_GlobalInvocationID);

  if (pos.x >= uBlock.weight_sizes.x || pos.y >= uBlock.weight_sizes.y ||
      pos.z >= uBlock.weight_sizes.w * uBlock.weight_c_depth) {
    return;
  }

  const int o = pos.z / uBlock.weight_c_depth;
  const int c4 = pos.z % uBlock.weight_c_depth;
  const int gout_lane = o % 4;
  const int per_group = uBlock.groups == 1
      ? uBlock.weight_sizes.w
      : uBlock.weight_sizes.w / uBlock.groups;
  const int group = uBlock.groups == 1 ? 0 : o / per_group;
  const int cin_base = group * uBlock.weight_sizes.z;

  const int ky = pos.y;
  const int kx = pos.x;

  vec4 acc = vec4(0.0f);

  for (int n = 0; n < uBlock.in_sizes.w; ++n) {
    const int gout_z = n * uBlock.gout_c_depth + o / 4;
    for (int oy = 0; oy < uBlock.gout_sizes.y; ++oy) {
      const int iy = oy * uBlock.stride.y - uBlock.padding.y +
          ky * uBlock.dilation.y;
      if (iy < 0 || iy >= uBlock.in_sizes.y) {
        continue;
      }
      for (int ox = 0; ox < uBlock.gout_sizes.x; ++ox) {
        const int ix = ox * uBlock.stride.x - uBlock.padding.x +
            kx * uBlock.dilation.x;
        if (ix < 0 || ix >= uBlock.in_sizes.x) {
          continue;
        }
        const float go =
            fetch_lane(uGradOut, ivec3(ox, oy, gout_z), gout_lane);
        for (int lane = 0; lane < 4; ++lane) {
          const int c = c4 * 4 + lane;
          if (c >= uBlock.weight_sizes.z) {
            continue;
          }
          const int channel = cin_base + c;
          const int in_z = n * uBlock.in_c_depth + channel / 4;
          const float value =
              fetch_lane(uInput, ivec3(ix, iy, in_z), channel % 4);
          acc[lane] += value * go;
        }
      }
    }
  }

  imageStore(uOutput, pos, acc);
}
