#version 450 core
// clang-format off
#define PRECISION ${PRECISION}
// clang-format on

layout(std430) buffer;

/*
 * Running extremum of a single-precision payload along one axis over linear
 * storage.  A workgroup owns one scan row and splits it into chunks, and every
 * lane owns four consecutive positions of a chunk: the lane folds its own four
 * positions into a segment winner, the workgroup folds the segment winners
 * across the lanes, and every lane writes its positions with the winner of
 * everything up to and including them.  The chunk winner carries into the next
 * chunk, so the walk is serial only across chunks while 256 lanes carry each
 * chunk together.
 *
 * A later element that equals the running winner takes over, so the index names
 * the latest position attaining the extremum.  A non-number always takes over
 * and then keeps the row, because a non-number accumulator wins every later
 * comparison; that is the fold the host kernels implement.  A position past the
 * axis holds no candidate at all, so a short chunk cannot replace the winner a
 * real position established.
 */
layout(set = 0, binding = 0) buffer PRECISION restrict writeonly ValueBuffer {
  float data[];
}
uValues;
layout(set = 0, binding = 1) buffer PRECISION restrict writeonly IndexBuffer {
  int data[];
}
uIndices;
layout(set = 0, binding = 2) buffer PRECISION restrict readonly InputBuffer {
  float data[];
}
uInput;
layout(set = 0, binding = 3) uniform PRECISION restrict Block {
  // Length of the scanned axis
  int axis_size;
  // Element count of the trailing dimensions
  int inner;
  // Scan rows, one per (leading block, inner position) pair
  int rows;
  // Unused: a single-precision element owns a whole word
  int word_lane;
  // Whether the running value is the maximum (1) or the minimum (0)
  int is_max;
  int fill;
}
uBlock;

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

const int kLanes = 256;
const int kPerLane = 4;
const int kChunk = kLanes * kPerLane;

// The identity of the fold names no position, and comparison starts below every
// finite value the way the serial walk does.
float neg_inf_value() {
  return uintBitsToFloat(0xff800000u);
}

float pos_inf_value() {
  return uintBitsToFloat(0x7f800000u);
}

shared float s_value[kLanes];
shared int s_index[kLanes];

struct Winner {
  float value;
  int index;
};

Winner identity_winner() {
  return Winner(uBlock.is_max != 0 ? neg_inf_value() : pos_inf_value(), -1);
}

bool takes_over(const float candidate, const float best) {
  if (isnan(candidate)) {
    return true;
  }
  if (isnan(best)) {
    return false;
  }
  return uBlock.is_max != 0 ? candidate >= best : candidate <= best;
}

// Winner of two folds, the second one being the later part of the row.
Winner join_winner(const Winner earlier, const Winner later) {
  if (later.index < 0) {
    return earlier;
  }
  if (earlier.index < 0) {
    return later;
  }
  return takes_over(later.value, earlier.value) ? later : earlier;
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

  Winner carry = identity_winner();
  for (int chunk_start = 0; chunk_start < uBlock.axis_size;
       chunk_start += kChunk) {
    const int segment = chunk_start + tid * kPerLane;

    // Fold this lane's own positions, keeping the running winner of the
    // segment so the final writes only join one shared winner.
    Winner prefix[kPerLane];
    Winner running = identity_winner();
    for (int j = 0; j < kPerLane; ++j) {
      const int p = segment + j;
      if (p < uBlock.axis_size) {
        const float v = uInput.data[base + p * uBlock.inner + inner_pos];
        if (running.index < 0 || takes_over(v, running.value)) {
          running = Winner(v, p);
        }
      }
      prefix[j] = running;
    }

    // Inclusive fold of the per-lane segment winners, which is both the winner
    // every segment inherits and the carry the next chunk continues.
    s_value[tid] = running.value;
    s_index[tid] = running.index;
    barrier();
    for (int stride = 1; stride < kLanes; stride <<= 1) {
      const Winner earlier = tid >= stride
          ? Winner(s_value[tid - stride], s_index[tid - stride])
          : identity_winner();
      barrier();
      const Winner folded =
          join_winner(earlier, Winner(s_value[tid], s_index[tid]));
      s_value[tid] = folded.value;
      s_index[tid] = folded.index;
      barrier();
    }
    const Winner segment_base = tid == 0
        ? carry
        : join_winner(
              carry, Winner(s_value[tid - 1], s_index[tid - 1]));
    const Winner chunk_winner = Winner(s_value[kLanes - 1], s_index[kLanes - 1]);

    for (int j = 0; j < kPerLane; ++j) {
      const int p = segment + j;
      if (p < uBlock.axis_size) {
        const int index = base + p * uBlock.inner + inner_pos;
        const Winner written = join_winner(segment_base, prefix[j]);
        uValues.data[index] = written.value;
        uIndices.data[index] = written.index;
      }
    }

    carry = join_winner(carry, chunk_winner);
    // The shared winners above are read before the writes, but lanes reach the
    // next chunk's store at different times; the barrier keeps a fast lane from
    // overwriting a winner a slow lane has not read yet.
    barrier();
  }
}
