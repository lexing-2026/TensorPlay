#version 450 core
// clang-format off
#define PRECISION ${PRECISION}
#define FORMAT ${FORMAT}

#define GREATER ${GREATER}
// clang-format on

layout(std430) buffer;

/*
 * Single-axis extremum reduction over buffer storage, for shapes whose
 * extents exceed the 3-D image axis limit.  A workgroup owns one sort row and
 * the lanes walk that row's axis together: lane `i` visits axis positions
 * `i`, `i + 256`, ... and the shared-memory tree folds the per-lane winners
 * into the single value the row emits.  Consecutive lanes therefore read
 * consecutive words whenever the reduced axis is contiguous, and every lane
 * of the workgroup carries part of the row instead of one lane carrying all
 * of it.
 *
 * `total` is the element count of the payload; the walk stops at it so a tile
 * grid that does not divide the payload evenly never reads past the last
 * element.  Comparisons are strict, keeping the first occurrence when several
 * elements tie.  A lane that is not a number wins the row and nothing
 * displaces it afterwards, so both ends of a range name it.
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
shared float s_win[kLanes];

// True when `candidate` should replace `held`.  A not-a-number candidate wins
// outright; the caller keeps the fold from leaving a not-a-number behind.
bool displaces(const float candidate, const float held) {
  // clang-format off
  $if GREATER == 1:
    return isnan(candidate) || candidate > held;
  $else:
    return isnan(candidate) || candidate < held;
  // clang-format on
}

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

  // Both ends of the range are absorbing, so every lane may start from the
  // same end without asking which positions it will visit.
  // clang-format off
  $if GREATER == 1:
    float best = uintBitsToFloat(0xFF800000u);
  $else:
    float best = uintBitsToFloat(0x7F800000u);
  // clang-format on
  for (int i = tid; i < count; i += kLanes) {
    const float value = uInput.data[base + i * uBlock.inner + inner_pos];
    if (!isnan(best) && displaces(value, best)) {
      best = value;
    }
  }

  s_win[tid] = best;
  barrier();

  for (int stride = kLanes / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      const float other = s_win[tid + stride];
      if (!isnan(s_win[tid]) && displaces(other, s_win[tid])) {
        s_win[tid] = other;
      }
    }
    barrier();
  }

  if (tid == 0) {
    uOutput.data[row] = s_win[0];
  }
}
