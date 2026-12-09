#version 450 core
// clang-format off
#define PRECISION ${PRECISION}
#define PAD_MODE ${PAD_MODE}
#define DTYPE ${DTYPE}
// clang-format on

layout(std430) buffer;

$if DTYPE == "int":
  #define LANE ivec4
  #define CELL int
$else:
  #define LANE vec4
  #define CELL float

layout(set = 0, binding = 0) buffer PRECISION restrict writeonly Output {
  LANE data[];
}
uOutput;
layout(set = 0, binding = 1) buffer PRECISION restrict readonly Input {
  LANE data[];
}
uInput;
layout(set = 0, binding = 2) uniform PRECISION restrict Block {
  // Logical sizes of the input and of the answer, as (outer, d1, d2, d3):
  // the axes above the padded ones are folded into the leading slot, and the
  // three trailing slots stand for the last three axes, a rank shorter than
  // three leaving the unused slots at one.
  ivec4 src_sizes;
  ivec4 dst_sizes;
  // (left, right) padding of each trailing axis, innermost first.
  ivec2 pad_d1;
  ivec2 pad_d2;
  ivec2 pad_d3;
  // Elements of the answer.
  int total;
  int fill;
}
uBlock;

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

/*
 * One padded coordinate back onto the element it repeats: the interior maps
 * straight through, and each of the two edges wraps (circular), reflects
 * (reflect) or holds still (replicate).  A coordinate that a negative pad
 * cropped out of the interior lands in the same two branches, so cropping and
 * padding share this one map.
 */
int pad_source_coord(const int q, const int left, const int size) {
  const int src = q - left;
  if (src >= 0 && src < size) {
    return src;
  }
  // clang-format off
  $if PAD_MODE == 0:
    // Mirror without repeating the edge element.
    if (src < 0) {
      return -src;
    }
    return 2 * size - 2 - src;
  $elif PAD_MODE == 1:
    // Hold the edge element.
    return clamp(src, 0, size - 1);
  $else:
    // Wrap around by whole turns.  A signed remainder of a negative operand
    // has no defined sign, so the turn is counted by stepping instead.
    int wrapped = src;
    while (wrapped < 0) {
      wrapped += size;
    }
    while (wrapped >= size) {
      wrapped -= size;
    }
    return wrapped;
  // clang-format on
}

void main() {
  const uint slot = gl_GlobalInvocationID.x;
  const uint first = slot * 4u;
  if (first >= uint(uBlock.total)) {
    return;
  }

  const int outer_size = uBlock.src_sizes.x;
  const int d1 = uBlock.src_sizes.y;
  const int d2 = uBlock.src_sizes.z;
  const int d3 = uBlock.src_sizes.w;
  const int o3 = uBlock.dst_sizes.w;
  const int o2 = uBlock.dst_sizes.z;
  const int o1 = uBlock.dst_sizes.y;

  CELL held[4];
  for (uint lane = 0u; lane < 4u; ++lane) {
    held[lane] = CELL(0);
  }
  for (uint lane = 0u; lane < 4u; ++lane) {
    const uint element = first + lane;
    if (element >= uint(uBlock.total)) {
      break;
    }
    // The answer is walked in its own row-major order; the axes above the
    // padded ones ride in the leading slot unchanged.
    int rest = int(element);
    const int q3 = rest % o3;
    rest /= o3;
    const int q2 = rest % o2;
    rest /= o2;
    const int q1 = rest % o1;
    rest /= o1;
    const int outer = rest;
    if (outer >= outer_size) {
      break;
    }

    const int s3 = pad_source_coord(q3, uBlock.pad_d3.x, d3);
    const int s2 = pad_source_coord(q2, uBlock.pad_d2.x, d2);
    const int s1 = pad_source_coord(q1, uBlock.pad_d1.x, d1);
    const int src = ((outer * d1 + s1) * d2 + s2) * d3 + s3;
    held[lane] = uInput.data[uint(src) >> 2u][uint(src) & 3u];
  }

  LANE word;
  for (uint lane = 0u; lane < 4u; ++lane) {
    word[lane] = held[lane];
  }
  uOutput.data[slot] = word;
}
