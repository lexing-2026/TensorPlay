#version 450 core
// clang-format off
#define PRECISION ${PRECISION}
#define FORMAT ${FORMAT}

#define GREATER ${GREATER}
#define HALF ${HALF}
// clang-format on

layout(std430) buffer;

/*
 * First of the two passes that name the extremum position over a linear payload
 * that collapses into a single row.  The row is split into fixed tiles, and one
 * workgroup owns one tile: the lanes walk that tile together, lane `i` visiting
 * positions `i`, `i + 256`, ..., and the shared-memory tree folds the per-lane
 * winners.  Splitting the row keeps every tile on a full workgroup instead of
 * handing the whole row to a single workgroup.
 *
 * Each tile emits its winning value as its float bits and its winning position
 * inside the tile, packed into one pair so the combine pass can compare values
 * and still recover the global position.  `total` bounds the walk, so a final
 * tile that does not divide the payload evenly cannot read past the last
 * element.  Strict comparisons keep the earliest position of a tied set, and a
 * lane that is not a number owns the tile.
 */
layout(set = 0, binding = 0) buffer PRECISION restrict writeonly Output {
  uvec2 data[];
}
uOutput;
// clang-format off
$if HALF == 1:
  layout(set = 0, binding = 1) buffer PRECISION restrict readonly Input {
    uint data[];
  }
  uInput;
$else:
  layout(set = 0, binding = 1) buffer PRECISION restrict readonly Input {
    float data[];
  }
  uInput;
// clang-format on
layout(set = 0, binding = 2) uniform PRECISION restrict Block {
  int axis_size;
  int inner;
  int tiles;
  int greater;
  int total;
}
uBlock;

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

const int kLanes = 256;
shared float s_value[kLanes];
shared int s_index[kLanes];

float element_at(const in int index) {
  // clang-format off
  $if HALF == 1:
    const vec2 pair = unpackHalf2x16(uInput.data[index >> 1]);
    return (index & 1) == 0 ? pair.x : pair.y;
  $else:
    return uInput.data[index];
  // clang-format on
}

// Whether a candidate (value, position) takes the tile from the pair held.  A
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
  const int tile = int(gl_WorkGroupID.x);
  const int tid = int(gl_LocalInvocationIndex);
  if (tile >= uBlock.tiles) {
    return;
  }
  const int base = tile * uBlock.axis_size;
  const int count = min(uBlock.axis_size, uBlock.total - base);

  // Lanes with no candidate hold a sentinel that loses every comparison, so
  // its sign follows the search direction: a minimum search needs the largest
  // finite value, a maximum search the smallest.
  float best = uBlock.greater != 0 ? -3.4e38 : 3.4e38;
  int best_index = tid;
  if (tid < count) {
    best = element_at(base + tid);
  }
  for (int i = tid + kLanes; i < count; i += kLanes) {
    const float value = element_at(base + i);
    if (takes_row(value, i, best, best_index, uBlock.greater)) {
      best = value;
      best_index = i;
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
    uOutput.data[tile] = uvec2(floatBitsToUint(s_value[0]), uint(s_index[0]));
  }
}
