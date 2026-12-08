#version 450 core
// clang-format off
#define PRECISION ${PRECISION}
// clang-format on

layout(std430) buffer;

/*
 * Statistics of a row softmax over a half-precision linear payload.  The
 * maximum and the max-shifted exponential sum are released per row, so a caller
 * normalizes every position without walking the axis again.  Two neighbouring
 * elements share one 32-bit word, so the row walk reads a word and picks the
 * field of the position it wants.
 *
 * Two mappings share the shader, chosen by the row layout:
 *
 *  - the axis mapping gives one workgroup one row and lets its 256 lanes
 *    stride along the axis, which keeps consecutive lanes on consecutive
 *    positions when a row is contiguous;
 *  - the row mapping gives one lane one row and lets the workgroup cover 256
 *    consecutive rows, which keeps consecutive lanes on consecutive inner
 *    positions when the axis is not the innermost one and a row is therefore
 *    strided.
 */
layout(set = 0, binding = 0) buffer PRECISION restrict writeonly Stats {
  float data[];
}
uStats;
layout(set = 0, binding = 1) buffer PRECISION restrict readonly Input {
  uint data[];
}
uInput;
layout(set = 0, binding = 2) uniform PRECISION restrict Block {
  // Length of the normalized axis
  int axis_size;
  // Element count of the trailing dimensions
  int inner;
  // Normalized rows, one per (leading block, inner position) pair
  int rows;
  // Whether a lane owns a whole row (1) or one position of a row (0)
  int lane_along_inner;
}
uBlock;

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

shared float s_reduce[256];

float element_at(const in int index) {
  const vec2 pair = unpackHalf2x16(uInput.data[index >> 1]);
  return (index & 1) == 0 ? pair.x : pair.y;
}

// Folds one whole row from a single lane, for the mapping whose lanes are the
// rows themselves.  Neighbouring lanes own neighbouring positions of the same
// axis step, and two of them share an input word, so the walk stays coalesced.
void fold_own_row(const int row) {
  const int outer = row / uBlock.inner;
  const int inner_pos = row - outer * uBlock.inner;
  const int base = outer * (uBlock.axis_size * uBlock.inner);

  float mx = -3.4e38;
  for (int i = 0; i < uBlock.axis_size; ++i) {
    mx = max(mx, element_at(base + i * uBlock.inner + inner_pos));
  }
  float total = 0.0;
  for (int i = 0; i < uBlock.axis_size; ++i) {
    total += exp(element_at(base + i * uBlock.inner + inner_pos) - mx);
  }
  uStats.data[2 * row] = mx;
  uStats.data[2 * row + 1] = total;
}

void main() {
  const int tid = int(gl_LocalInvocationIndex);
  if (uBlock.lane_along_inner != 0) {
    const int row = int(gl_GlobalInvocationID.x);
    if (row < uBlock.rows) {
      fold_own_row(row);
    }
    return;
  }

  const int row = int(gl_WorkGroupID.x);
  if (row >= uBlock.rows) {
    return;
  }
  const int outer = row / uBlock.inner;
  const int inner_pos = row - outer * uBlock.inner;
  const int base = outer * (uBlock.axis_size * uBlock.inner);

  float mx = -3.4e38;
  for (int i = tid; i < uBlock.axis_size; i += 256) {
    mx = max(mx, element_at(base + i * uBlock.inner + inner_pos));
  }
  s_reduce[tid] = mx;
  barrier();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_reduce[tid] = max(s_reduce[tid], s_reduce[tid + stride]);
    }
    barrier();
  }
  const float row_mx = s_reduce[0];

  float total = 0.0;
  for (int i = tid; i < uBlock.axis_size; i += 256) {
    total += exp(element_at(base + i * uBlock.inner + inner_pos) - row_mx);
  }
  s_reduce[tid] = total;
  barrier();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_reduce[tid] += s_reduce[tid + stride];
    }
    barrier();
  }
  if (tid == 0) {
    uStats.data[2 * row] = row_mx;
    uStats.data[2 * row + 1] = s_reduce[0];
  }
}
