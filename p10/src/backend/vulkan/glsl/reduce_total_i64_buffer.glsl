#version 450 core
// clang-format off
#define PRECISION ${PRECISION}
// clang-format on

layout(std430) buffer;

#include "wide_ext.h"

/*
 * One axis of a wide payload folded into a total or a product over linear
 * storage.  An element owns a pair of words, low one first, and a workgroup
 * owns one row: the lanes walk that row's axis together, lane `i` visiting
 * axis positions `i`, `i + 256`, ..., and the shared-memory tree folds the
 * per-lane partials into the element the row emits.  Shapes whose reduced axis
 * is contiguous therefore read consecutive pairs, and every lane carries part
 * of the row instead of one lane carrying all of it.  `total` bounds the walk,
 * so a tile grid that does not divide the payload evenly cannot read past the
 * last element and a short tile contributes fewer terms.
 *
 * The accumulator stays a pair rather than reaching for a wider register: a
 * running total past every word lands where the counts it added would land,
 * which is what a count wrapped at its own width means.  Nothing here asks a
 * shader for 64-bit arithmetic.
 */
layout(set = 0, binding = 0) buffer PRECISION restrict writeonly Output {
  uvec2 data[];
}
uOutput;
layout(set = 0, binding = 1) buffer PRECISION restrict readonly Input {
  uvec2 data[];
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
shared uvec2 s_fold[kLanes];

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

  uvec2 folded = ${IDENTITY};
  for (int i = tid; i < count; i += kLanes) {
    folded = ${OPERATOR}(
        folded, uInput.data[base + i * uBlock.inner + inner_pos]);
  }

  s_fold[tid] = folded;
  barrier();

  for (int stride = kLanes / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_fold[tid] = ${OPERATOR}(s_fold[tid], s_fold[tid + stride]);
    }
    barrier();
  }

  if (tid == 0) {
    uOutput.data[row] = s_fold[0];
  }
}
