#version 450 core
// clang-format off
#define PRECISION ${PRECISION}
#define FORMAT ${FORMAT}

#define GREATER ${GREATER}
// clang-format on

layout(std430) buffer;

/*
 * Single-axis extremum of a signed-word payload over linear storage, for
 * shapes whose extents exceed the 3-D image axis limit.  A workgroup owns one
 * row and the lanes walk that row's axis together: lane `i` visits axis
 * positions `i`, `i + 256`, ... and the shared-memory tree folds the per-lane
 * winners into the single element the row emits.  Shapes whose reduced axis is
 * contiguous therefore read consecutive words, and every lane of the workgroup
 * carries part of the row instead of one lane carrying all of it.
 *
 * Both ends of a signed word are absorbing, so every lane starts from the end
 * it folds toward and no identity has to reach the counts a row can name.
 * `total` bounds the walk so a tile grid that does not divide the payload
 * evenly cannot read past the last element.  Comparisons are strict: the first
 * of tied elements stays the winner.  A count is ordered as the signed word it
 * names, never as a measurement, so nothing rounds on the way in.
 */
layout(set = 0, binding = 0) buffer PRECISION restrict writeonly Output {
  int data[];
}
uOutput;
layout(set = 0, binding = 1) buffer PRECISION restrict readonly Input {
  int data[];
}
uInput;
layout(set = 0, binding = 2) uniform PRECISION restrict Block {
  int axis_size;
  int inner;
  int rows;
  int total;
  int fill;
  int fill1;
}
uBlock;

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

const int kLanes = 256;
shared int s_win[kLanes];

void main() {
  const int row = int(gl_WorkGroupID.x);
  if (row >= uBlock.rows) {
    return;
  }
  const int tid = int(gl_LocalInvocationIndex);
  const int outer = row / uBlock.inner;
  const int inner_pos = row - outer * uBlock.inner;
  const int base = outer * (uBlock.axis_size * uBlock.inner);
  const int count = min(uBlock.axis_size, uBlock.total - base);

  // clang-format off
  $if GREATER == 1:
    int best = -2147483647 - 1;
  $else:
    int best = 2147483647;
  // clang-format on
  for (int i = tid; i < count; i += kLanes) {
    const int value = uInput.data[base + i * uBlock.inner + inner_pos];
    // clang-format off
    $if GREATER == 1:
      if (value > best) {
        best = value;
      }
    $else:
      if (value < best) {
        best = value;
      }
    // clang-format on
  }

  s_win[tid] = best;
  barrier();

  for (int stride = kLanes / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      const int other = s_win[tid + stride];
      // clang-format off
      $if GREATER == 1:
        if (other > s_win[tid]) {
          s_win[tid] = other;
        }
      $else:
        if (other < s_win[tid]) {
          s_win[tid] = other;
        }
      // clang-format on
    }
    barrier();
  }

  if (tid == 0) {
    uOutput.data[row] = s_win[0];
  }
}
