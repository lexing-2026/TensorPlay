#version 450 core
// clang-format off
#define PRECISION ${PRECISION}
// clang-format on

layout(std430) buffer;

/*
 * Running extremum of a signed-word payload along one axis over linear storage.
 * A workgroup owns one scan row and splits it into chunks, and every lane owns
 * four consecutive positions of a chunk: the lane folds its own four positions
 * into a segment winner, the workgroup folds the segment winners across the
 * lanes, and every lane writes its positions with the winner of everything up to
 * and including them.  The chunk winner carries into the next chunk.
 *
 * An equal value takes over, so the index names the latest position attaining
 * the extremum.  A position past the axis holds no candidate at all, so a short
 * chunk cannot replace the winner a real position established.
 */
layout(set = 0, binding = 0) buffer PRECISION restrict writeonly ValueBuffer {
  int data[];
}
uValues;
layout(set = 0, binding = 1) buffer PRECISION restrict writeonly IndexBuffer {
  int data[];
}
uIndices;
layout(set = 0, binding = 2) buffer PRECISION restrict readonly InputBuffer {
  int data[];
}
uInput;
layout(set = 0, binding = 3) uniform PRECISION restrict Block {
  // Length of the scanned axis
  int axis_size;
  // Element count of the trailing dimensions
  int inner;
  // Scan rows, one per (leading block, inner position) pair
  int rows;
  // Unused: a signed word is a whole element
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

shared int s_value[kLanes];
shared int s_index[kLanes];

struct Winner {
  int value;
  int index;
};

Winner identity_winner() {
  return Winner(
      uBlock.is_max != 0 ? int(0x80000000u) : int(0x7fffffffu), -1);
}

// Winner of two folds, the second one being the later part of the row.
Winner join_winner(const Winner earlier, const Winner later) {
  if (later.index < 0) {
    return earlier;
  }
  if (earlier.index < 0) {
    return later;
  }
  const bool takes = uBlock.is_max != 0 ? later.value >= earlier.value
                                        : later.value <= earlier.value;
  return takes ? later : earlier;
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

    Winner prefix[kPerLane];
    Winner running = identity_winner();
    for (int j = 0; j < kPerLane; ++j) {
      const int p = segment + j;
      if (p < uBlock.axis_size) {
        const int v = uInput.data[base + p * uBlock.inner + inner_pos];
        const bool takes = running.index < 0 ||
            (uBlock.is_max != 0 ? v >= running.value : v <= running.value);
        if (takes) {
          running = Winner(v, p);
        }
      }
      prefix[j] = running;
    }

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
        : join_winner(carry, Winner(s_value[tid - 1], s_index[tid - 1]));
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
    barrier();
  }
}
