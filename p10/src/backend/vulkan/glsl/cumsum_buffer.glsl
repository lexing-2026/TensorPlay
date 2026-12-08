#version 450 core
// clang-format off
#define PRECISION ${PRECISION}
#define FORMAT ${FORMAT}
// clang-format on

layout(std430) buffer;

/*
 * Inclusive prefix sum along one axis over linear storage.  A workgroup owns one
 * scan row and splits it into chunks, and every lane owns four consecutive
 * positions of a chunk: the lane folds its own four positions into a running
 * prefix, the workgroup scans the four-position totals across the lanes, and
 * each lane writes its positions with the sum of every position before them.
 * The total of a finished chunk carries into the next one, so the walk is
 * serial only across chunks while 256 lanes carry each chunk together.
 *
 * A row decomposes into an outer block and an inner run; positions of one row
 * are `inner` words apart, and neighbouring rows sit beside each other within
 * the run.  A chunk that runs past the axis holds the additive identity for
 * the missing positions, so its total only counts the positions that exist.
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
  int word_lane;
}
uBlock;

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

const int kLanes = 256;
const int kPerLane = 4;
const int kChunk = kLanes * kPerLane;

shared float s_scan[kLanes];

void main() {
  const int row = int(gl_WorkGroupID.x);
  if (row >= uBlock.rows) {
    return;
  }
  const int tid = int(gl_LocalInvocationIndex);
  const int outer = row / uBlock.inner;
  const int inner_pos = row - outer * uBlock.inner;
  const int base = outer * (uBlock.axis_size * uBlock.inner);

  float carry = 0.0;
  for (int chunk_start = 0; chunk_start < uBlock.axis_size;
       chunk_start += kChunk) {
    const int segment = chunk_start + tid * kPerLane;

    // Fold this lane's own positions, keeping the running prefix of the
    // segment so the final writes only add one shared offset.
    float prefix[kPerLane];
    for (int j = 0; j < kPerLane; ++j) {
      const int p = segment + j;
      const float v = p < uBlock.axis_size
          ? uInput.data[base + p * uBlock.inner + inner_pos]
          : 0.0;
      prefix[j] = j == 0 ? v : prefix[j - 1] + v;
    }

    // Inclusive scan of the per-lane segment totals, which is both the offset
    // every segment starts from and the carry the next chunk continues.
    s_scan[tid] = prefix[kPerLane - 1];
    barrier();
    for (int stride = 1; stride < kLanes; stride <<= 1) {
      const float previous = tid >= stride ? s_scan[tid - stride] : 0.0;
      barrier();
      s_scan[tid] += previous;
      barrier();
    }
    const float segment_base = carry + s_scan[tid] - prefix[kPerLane - 1];
    const float chunk_total = s_scan[kLanes - 1];

    for (int j = 0; j < kPerLane; ++j) {
      const int p = segment + j;
      if (p < uBlock.axis_size) {
        uOutput.data[base + p * uBlock.inner + inner_pos] =
            segment_base + prefix[j];
      }
    }

    carry += chunk_total;
    // The totals above are read before the writes, but lanes reach the next
    // chunk's store at different times; the barrier keeps a fast lane from
    // overwriting a total a slow lane has not read yet.
    barrier();
  }
}
