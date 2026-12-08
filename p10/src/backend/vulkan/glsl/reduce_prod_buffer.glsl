#version 450 core
// clang-format off
#define PRECISION ${PRECISION}
#define FORMAT ${FORMAT}
// clang-format on

layout(std430) buffer;

/*
 * Single-axis product reduction over buffer storage, for shapes whose extents
 * exceed the 3-D image axis limit.  A workgroup owns one sort row and the lanes
 * walk that row's axis together: lane `i` visits axis positions `i`,
 * `i + 256`, ... and the shared-memory tree multiplies the per-lane partial
 * products into the single value the row emits.  Consecutive lanes therefore
 * read consecutive words whenever the reduced axis is contiguous, and every
 * lane of the workgroup carries part of the row instead of one lane carrying
 * all of it.
 *
 * `total` is the element count of the payload; the walk stops at it so a tile
 * grid that does not divide the payload evenly never reads past the last
 * element.  A lane that visits nothing holds the multiplicative identity, so
 * it contributes nothing to the fold, and a not-a-number factor carries
 * through the product exactly as it would element by element.
 */
layout(set = 0, binding = 0) buffer PRECISION restrict writeonly Output {
  float data[];
}
uOutput;
layout(set = 0, binding = 1) buffer PRECISION restrict readonly Input {
  float data[];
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
shared float s_fold[kLanes];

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

  float folded = 1.0;
  for (int i = tid; i < count; i += kLanes) {
    folded *= uInput.data[base + i * uBlock.inner + inner_pos];
  }

  s_fold[tid] = folded;
  barrier();

  for (int stride = kLanes / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_fold[tid] *= s_fold[tid + stride];
    }
    barrier();
  }

  if (tid == 0) {
    uOutput.data[row] = s_fold[0];
  }
}
