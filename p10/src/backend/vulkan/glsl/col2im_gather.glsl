#version 450 core
// clang-format off
#define PRECISION ${PRECISION}
// clang-format on

layout(std430) buffer;

layout(set = 0, binding = 0) buffer PRECISION restrict writeonly Output {
  vec4 data[];
}
uOutput;
layout(set = 0, binding = 1) buffer PRECISION restrict readonly Input {
  vec4 data[];
}
uInput;
layout(set = 0, binding = 2) uniform PRECISION restrict Block {
  // Planes of the operand: channels and the two spatial extents of the
  // answer, plus the shape the windows were unfolded from.
  int channels;
  int out_h;
  int out_w;
  int in_h;
  int in_w;
  // Window shape and how it moves.
  int kh;
  int kw;
  int stride_h;
  int stride_w;
  int pad_h;
  int pad_w;
  int dil_h;
  int dil_w;
  // Entries per plane and elements of the operand.
  int entries;
  int positions;
  int total;
}
uBlock;

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

/*
 * One element of the folding: every window that covered this operand
 * position contributes its entry, so the answer gathers the entries instead
 * of letting them collide.  A window only reaches a position when the offset
 * it starts from is a whole number of strides away and lands inside the
 * unfolded grid.
 */
void main() {
  const uint slot = gl_GlobalInvocationID.x;
  const uint first = slot * 4u;
  if (first >= uint(uBlock.total)) {
    return;
  }

  const int out_h = uBlock.out_h;
  const int out_w = uBlock.out_w;
  const int in_h = uBlock.in_h;
  const int in_w = uBlock.in_w;
  const int channels = uBlock.channels;
  const int kw = uBlock.kw;
  const int kh = uBlock.kh;
  const int entries = uBlock.entries;
  const int positions = uBlock.positions;

  float held[4];
  for (uint lane = 0u; lane < 4u; ++lane) {
    held[lane] = 0.0f;
  }
  for (uint lane = 0u; lane < 4u; ++lane) {
    const uint element = first + lane;
    if (element >= uint(uBlock.total)) {
      break;
    }
    int rest = int(element);
    const int column = rest % in_w;
    rest /= in_w;
    const int row = rest % in_h;
    rest /= in_h;
    const int channel = rest % channels;
    rest /= channels;
    const int batch = rest;
    if (batch < 0) {
      break;
    }

    float sum = 0.0f;
    for (int kh_i = 0; kh_i < kh; ++kh_i) {
      const int ih = row + uBlock.pad_h - kh_i * uBlock.dil_h;
      if (ih < 0) {
        continue;
      }
      if (ih % uBlock.stride_h != 0) {
        continue;
      }
      const int oh = ih / uBlock.stride_h;
      if (oh >= out_h) {
        continue;
      }
      for (int kw_i = 0; kw_i < kw; ++kw_i) {
        const int iw = column + uBlock.pad_w - kw_i * uBlock.dil_w;
        if (iw < 0) {
          continue;
        }
        if (iw % uBlock.stride_w != 0) {
          continue;
        }
        const int ow = iw / uBlock.stride_w;
        if (ow >= out_w) {
          continue;
        }
        const int entry = channel * kh * kw + kh_i * kw + kw_i;
        const int source =
            (batch * entries + entry) * positions + oh * out_w + ow;
        sum += uInput.data[uint(source) >> 2u][uint(source) & 3u];
      }
    }
    held[lane] = sum;
  }

  vec4 word;
  for (uint lane = 0u; lane < 4u; ++lane) {
    word[lane] = held[lane];
  }
  uOutput.data[slot] = word;
}
