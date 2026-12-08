#version 450 core
// clang-format off
#define PRECISION ${PRECISION}
#define FORMAT ${FORMAT}

#define GREATER ${GREATER}
// clang-format on

layout(std430) buffer;

/*
 * Second of the two passes that name the extremum position over a linear payload
 * that collapses into a single row.  The first pass left one (value bits,
 * position inside the tile) pair per tile; one workgroup here walks those pairs
 * together, lane `i` visiting tiles `i`, `i + 256`, ..., and the shared-memory
 * tree picks the extremum value with the smallest global axis position.
 *
 * The global position is the tile index times the tile extent plus the position
 * inside the tile, so the combine needs no state beyond what the first pass
 * wrote.  Strict comparisons keep the earliest position of a tied set, and a
 * tile that is not a number owns the row.
 */
layout(set = 0, binding = 0) buffer PRECISION restrict writeonly Output {
  int data[];
}
uOutput;
layout(set = 0, binding = 1) buffer PRECISION restrict readonly Input {
  uvec2 data[];
}
uInput;
layout(set = 0, binding = 2) uniform PRECISION restrict Block {
  int axis_size;
  int tile_size;
  int rows;
  int greater;
}
uBlock;

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

const int kLanes = 256;
shared float s_value[kLanes];
shared int s_index[kLanes];

// Whether a candidate (value, position) takes the row from the pair held.  A
// held lane that is not a number keeps its position against a numeric
// candidate and yields only to an earlier lane that is not a number either.
bool takes_row(const in float value, const in int index, const in float best,
               const in int best_index, const in int greater) {
  const bool is_nan = isnan(value);
  if (isnan(best)) {
    return is_nan && index < best_index;
  }
  if (is_nan) {
    return true;
  }
  const bool lower_index = index < best_index;
  return greater != 0 ? (value > best || (value == best && lower_index))
                      : (value < best || (value == best && lower_index));
}

void main() {
  const int tid = int(gl_LocalInvocationIndex);
  const int count = uBlock.axis_size;

  float best = uBlock.greater != 0 ? -3.4e38 : 3.4e38;
  int best_index = 0x7FFFFFFF;
  for (int tile = tid; tile < count; tile += kLanes) {
    const float value = uintBitsToFloat(uInput.data[tile].x);
    const int index =
        tile * uBlock.tile_size + int(uInput.data[tile].y);
    if (takes_row(value, index, best, best_index, uBlock.greater)) {
      best = value;
      best_index = index;
    }
  }
  s_value[tid] = best;
  s_index[tid] = best_index;
  barrier();

  for (int stride = kLanes / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      const float a = s_value[tid];
      const float b = s_value[tid + stride];
      const int ia = s_index[tid];
      const int ib = s_index[tid + stride];
      if (takes_row(b, ib, a, ia, uBlock.greater)) {
        s_value[tid] = b;
        s_index[tid] = ib;
      }
    }
    barrier();
  }

  if (tid == 0) {
    uOutput.data[0] = s_index[0];
  }
}
