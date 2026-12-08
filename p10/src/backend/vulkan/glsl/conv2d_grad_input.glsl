#version 450 core
// clang-format off
#define PRECISION ${PRECISION}
#define FORMAT ${FORMAT}
// clang-format on

layout(std430) buffer;

layout(set = 0, binding = 0, FORMAT) uniform PRECISION restrict writeonly image3D uOutput;
layout(set = 0, binding = 1) uniform PRECISION sampler3D uGradOut;
layout(set = 0, binding = 2) uniform PRECISION sampler3D uWeight;
layout(set = 0, binding = 3) uniform PRECISION restrict Block {
  // (W, H, C, N) sizes of the answer, the operand the forward pass read
  ivec4 out_sizes;
  // (OW, OH, O, N) sizes of the gradient the forward pass produced
  ivec4 gout_sizes;
  // (KW, KH, C/g, O) sizes of the weight
  ivec4 weight_sizes;
  ivec2 stride;
  ivec2 padding;
  ivec2 dilation;
  int out_c_depth;    // ceil(C / 4)
  int gout_c_depth;   // ceil(O / 4)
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
 * Gradient of the operand of a 2D correlation.  An input position collects
 * the gradient of every output position whose receptive field covers it:
 *
 *   din[n][c][iy][ix] = sum_{o,ky,kx} gout[n][o][oy][ox] * w[o][c][ky][kx]
 *
 * with oy = (iy + p - ky*d) / s and likewise on x, contributing only when
 * the division is exact and the output position exists.  One invocation
 * answers the four input channels of one texel.
 *
 * A single group narrows the output channels every lane reads, so the tap
 * walk stays outside the channel walk and the incoming gradient is fetched
 * once per position.  With several groups the packed lanes can belong to
 * different groups, so each lane walks its own group's channels instead.
 */
void main() {
  const ivec3 pos = ivec3(gl_GlobalInvocationID);

  if (pos.x >= uBlock.out_sizes.x || pos.y >= uBlock.out_sizes.y ||
      pos.z >= uBlock.out_sizes.w * uBlock.out_c_depth) {
    return;
  }

  const int iw = pos.x;
  const int ih = pos.y;
  const int n = pos.z / uBlock.out_c_depth;
  const int c4 = pos.z % uBlock.out_c_depth;
  const int gout_z = n * uBlock.gout_c_depth;

  vec4 acc = vec4(0.0f);

  if (uBlock.groups == 1) {
    for (int ky = 0; ky < uBlock.weight_sizes.y; ++ky) {
      const int ty = ih + uBlock.padding.y - ky * uBlock.dilation.y;
      if (ty < 0 || ty % uBlock.stride.y != 0) {
        continue;
      }
      const int oh = ty / uBlock.stride.y;
      if (oh >= uBlock.gout_sizes.y) {
        continue;
      }
      for (int kx = 0; kx < uBlock.weight_sizes.x; ++kx) {
        const int tx = iw + uBlock.padding.x - kx * uBlock.dilation.x;
        if (tx < 0 || tx % uBlock.stride.x != 0) {
          continue;
        }
        const int ow = tx / uBlock.stride.x;
        if (ow >= uBlock.gout_sizes.x) {
          continue;
        }
        for (int o = 0; o < uBlock.weight_sizes.w; ++o) {
          const float go = fetch_lane(
              uGradOut, ivec3(ow, oh, gout_z + o / 4), o % 4);
          for (int lane = 0; lane < 4; ++lane) {
            const int c = c4 * 4 + lane;
            if (c >= uBlock.out_sizes.z) {
              continue;
            }
            const float weight = fetch_lane(
                uWeight,
                ivec3(kx, ky, o * uBlock.weight_c_depth + c / 4), c % 4);
            acc[lane] += weight * go;
          }
        }
      }
    }
  } else {
    const int per_group = uBlock.weight_sizes.w / uBlock.groups;
    for (int lane = 0; lane < 4; ++lane) {
      const int c = c4 * 4 + lane;
      if (c >= uBlock.out_sizes.z) {
        continue;
      }
      const int group = c / uBlock.weight_sizes.z;
      const int channel = c % uBlock.weight_sizes.z;
      for (int ky = 0; ky < uBlock.weight_sizes.y; ++ky) {
        const int ty = ih + uBlock.padding.y - ky * uBlock.dilation.y;
        if (ty < 0 || ty % uBlock.stride.y != 0) {
          continue;
        }
        const int oh = ty / uBlock.stride.y;
        if (oh >= uBlock.gout_sizes.y) {
          continue;
        }
        for (int kx = 0; kx < uBlock.weight_sizes.x; ++kx) {
          const int tx = iw + uBlock.padding.x - kx * uBlock.dilation.x;
          if (tx < 0 || tx % uBlock.stride.x != 0) {
            continue;
          }
          const int ow = tx / uBlock.stride.x;
          if (ow >= uBlock.gout_sizes.x) {
            continue;
          }
          for (int oo = 0; oo < per_group; ++oo) {
            const int o = group * per_group + oo;
            const float go = fetch_lane(
                uGradOut, ivec3(ow, oh, gout_z + o / 4), o % 4);
            const float weight = fetch_lane(
                uWeight,
                ivec3(kx, ky, o * uBlock.weight_c_depth + channel / 4),
                channel % 4);
            acc[lane] += weight * go;
          }
        }
      }
    }
  }

  imageStore(uOutput, pos, acc);
}
