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
  int in_c_depth;  // ceil(in C / 4)
  int out_c_depth; // ceil(out C / 4)
  // The spatial factor for the channel-to-space pair, or the group count for
  // the regrouping form.
  int factor;
  // 0: spread channels into space, 1: fold space back into channels,
  // 2: regroup channels.
  int mode;
}
uBlock;

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

/*
 * Channel regrouping permutes the payload: every output lane resolves the
 * source channel, height and width it stands for and reads that one lane, so
 * channel padding stays out of the mapping.
 */
void main() {
  const ivec3 pos = ivec3(gl_GlobalInvocationID);

  if (pos.x >= uBlock.out_sizes.x || pos.y >= uBlock.out_sizes.y ||
      pos.z >= uBlock.out_sizes.w * uBlock.out_c_depth) {
    return;
  }

  const int n = pos.z / uBlock.out_c_depth;
  const int c4 = pos.z % uBlock.out_c_depth;

  vec4 out_texel = vec4(0.0);
  for (int i = 0; i < 4; ++i) {
    const int c_out = c4 * 4 + i;
    if (c_out >= uBlock.out_sizes.z) {
      break;
    }

    int c_in;
    int h_in;
    int w_in;
    if (uBlock.mode == 0) {
      const int r = uBlock.factor;
      c_in = c_out * r * r + (pos.y % r) * r + (pos.x % r);
      h_in = pos.y / r;
      w_in = pos.x / r;
    } else if (uBlock.mode == 1) {
      const int r = uBlock.factor;
      const int sub = c_out % (r * r);
      c_in = c_out / (r * r);
      h_in = pos.y * r + sub / r;
      w_in = pos.x * r + sub % r;
    } else {
      const int per_group = uBlock.in_sizes.z / uBlock.factor;
      c_in = (c_out % uBlock.factor) * per_group + c_out / uBlock.factor;
      h_in = pos.y;
      w_in = pos.x;
    }

    out_texel[i] = texelFetch(
        uInput,
        ivec3(w_in, h_in, n * uBlock.in_c_depth + c_in / 4),
        0)[c_in % 4];
  }

  imageStore(uOutput, pos, out_texel);
}
