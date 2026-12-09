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
  // Planes of the operand: the channel count and the two spatial extents.
  int channels;
  int in_h;
  int in_w;
  // Window shape and the two spatial extents of the answer.
  int kh;
  int kw;
  int out_h;
  int out_w;
  // How the window moves and where it starts.
  int stride_h;
  int stride_w;
  int pad_h;
  int pad_w;
  int dil_h;
  int dil_w;
  // Patches per plane and elements of the answer.
  int entries;
  int total;
}
uBlock;

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

/*
 * One element of the unfolding: a (batch, entry, position) slot
 * names the operand element that the window places there, and a slot whose
 * window reaches outside the operand contributes a zero.
 */
void main() {
  const uint slot = gl_GlobalInvocationID.x;
  const uint first = slot * 4u;
  if (first >= uint(uBlock.total)) {
    return;
  }

  const int entries = uBlock.entries;
  const int out_h = uBlock.out_h;
  const int out_w = uBlock.out_w;
  const int positions = out_h * out_w;
  const int in_h = uBlock.in_h;
  const int in_w = uBlock.in_w;
  const int channels = uBlock.channels;
  const int kw = uBlock.kw;

  float held[4];
  for (uint lane = 0u; lane < 4u; ++lane) {
    held[lane] = 0.0f;
  }
  for (uint lane = 0u; lane < 4u; ++lane) {
    const uint element = first + lane;
    if (element >= uint(uBlock.total)) {
      break;
    }
    // The answer is walked in its own row-major order.
    int rest = int(element);
    const int position = rest % positions;
    rest /= positions;
    const int entry = rest % entries;
    rest /= entries;
    const int batch = rest;
    if (batch < 0) {
      break;
    }

    const int kw_i = entry % kw;
    const int kh_i = (entry / kw) % uBlock.kh;
    const int channel = entry / (kw * uBlock.kh);

    const int ow = position % out_w;
    const int oh = position / out_w;
    const int ih = oh * uBlock.stride_h - uBlock.pad_h + kh_i * uBlock.dil_h;
    const int iw = ow * uBlock.stride_w - uBlock.pad_w + kw_i * uBlock.dil_w;
    if (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w) {
      const int source =
          ((batch * channels + channel) * in_h + ih) * in_w + iw;
      held[lane] = uInput.data[uint(source) >> 2u][uint(source) & 3u];
    }
  }

  vec4 word;
  for (uint lane = 0u; lane < 4u; ++lane) {
    word[lane] = held[lane];
  }
  uOutput.data[slot] = word;
}
