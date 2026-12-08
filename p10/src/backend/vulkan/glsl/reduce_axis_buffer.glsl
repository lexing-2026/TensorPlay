#version 450 core
// clang-format off
#define PRECISION ${PRECISION}
#define FORMAT ${FORMAT}

#define MODE ${MODE}
// clang-format on

layout(std430) buffer;

// Single-axis reduction over linear storage, for shapes whose extents
// exceed the 3-D image axis limit.  A workgroup owns one sort row and the
// lanes walk that row's axis together: lane `i` visits axis positions
// `i`, `i + 256`, ... and the shared-memory tree folds the per-lane totals
// into the single value the row emits.  Consecutive lanes therefore read
// consecutive words whenever the reduced axis is contiguous, and every lane
// of the workgroup carries part of the row instead of one lane carrying all
// of it.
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
  int correction;
  float scale;
}
uBlock;

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

const int kLanes = 256;
shared float s_acc[kLanes];
// clang-format off
$if MODE == 1:
  shared float s_sq[kLanes];
// clang-format on

void main() {
  const int row = int(gl_WorkGroupID.x);
  if (row >= uBlock.rows) {
    return;
  }
  const int tid = int(gl_LocalInvocationIndex);
  const int outer = row / uBlock.inner;
  const int inner_pos = row - outer * uBlock.inner;
  const int base = outer * (uBlock.axis_size * uBlock.inner);
  // A row grid that tiles the payload in fixed chunks can end past its last
  // element, so the walk stops at the element count instead of at the tile
  // size.  Row grids that split the payload evenly are unaffected.
  const int count = min(uBlock.axis_size, uBlock.total - base);

  float acc = 0.0;
  // clang-format off
  $if MODE == 1:
    float sq = 0.0;
  // clang-format on
  for (int i = tid; i < count; i += kLanes) {
    const float v = uInput.data[base + i * uBlock.inner + inner_pos];
    acc += v;
    // clang-format off
    $if MODE == 1:
      sq += v * v;
    // clang-format on
  }

  s_acc[tid] = acc;
  // clang-format off
  $if MODE == 1:
    s_sq[tid] = sq;
  // clang-format on
  barrier();

  for (int stride = kLanes / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_acc[tid] += s_acc[tid + stride];
      // clang-format off
      $if MODE == 1:
        s_sq[tid] += s_sq[tid + stride];
      // clang-format on
    }
    barrier();
  }

  if (tid == 0) {
    // clang-format off
    $if MODE == 1:
      const float mean = s_acc[0] / float(uBlock.axis_size);
      uOutput.data[row] =
          (s_sq[0] / float(uBlock.axis_size) - mean * mean) *
          float(uBlock.axis_size) /
          float(max(uBlock.axis_size - uBlock.correction, 1));
    $else:
      uOutput.data[row] = s_acc[0] * uBlock.scale;
    // clang-format on
  }
}
