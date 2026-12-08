#version 450 core
// clang-format off
#define PRECISION ${PRECISION}
// clang-format on

layout(std430) buffer;

#include "wide_ext.h"

/*
 * Inclusive prefix sum of a wide payload over linear storage.  An element owns
 * a pair of words, low one first, and the running total is carried across the
 * pair by hand rather than reaching for a wider register: a prefix past every
 * word lands where the counts it added would land.
 *
 * A workgroup owns one scan row and splits it into chunks; every lane owns four
 * consecutive positions of a chunk, folds them into a segment prefix, the
 * workgroup scans the segment totals across the lanes, and each lane writes its
 * positions offset by the sum of everything before it.  A chunk that runs past
 * the axis holds the additive identity for the missing positions.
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
  // Length of the scanned axis
  int axis_size;
  // Element count of the trailing dimensions
  int inner;
  // Scan rows, one per (leading block, inner position) pair
  int rows;
  // Unused: a wide element owns a whole pair of words, so one pass covers a
  // row completely
  int word_lane;
}
uBlock;

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

const int kLanes = 256;
const int kPerLane = 4;
const int kChunk = kLanes * kPerLane;

shared uvec2 s_scan[kLanes];

void main() {
  const int row = int(gl_WorkGroupID.x);
  if (row >= uBlock.rows) {
    return;
  }
  const int tid = int(gl_LocalInvocationIndex);
  const int outer = row / uBlock.inner;
  const int inner_pos = row - outer * uBlock.inner;
  const int base = outer * (uBlock.axis_size * uBlock.inner);

  uvec2 carry = uvec2(0u, 0u);
  for (int chunk_start = 0; chunk_start < uBlock.axis_size;
       chunk_start += kChunk) {
    const int segment = chunk_start + tid * kPerLane;

    uvec2 prefix[kPerLane];
    for (int j = 0; j < kPerLane; ++j) {
      const int p = segment + j;
      const uvec2 v = p < uBlock.axis_size
          ? uInput.data[base + p * uBlock.inner + inner_pos]
          : uvec2(0u, 0u);
      prefix[j] = j == 0 ? v : wide_add(prefix[j - 1], v);
    }

    s_scan[tid] = prefix[kPerLane - 1];
    barrier();
    for (int stride = 1; stride < kLanes; stride <<= 1) {
      const uvec2 previous =
          tid >= stride ? s_scan[tid - stride] : uvec2(0u, 0u);
      barrier();
      s_scan[tid] = wide_add(s_scan[tid], previous);
      barrier();
    }
    const uvec2 segment_base =
        wide_add(carry, wide_sub(s_scan[tid], prefix[kPerLane - 1]));
    const uvec2 chunk_total = s_scan[kLanes - 1];

    for (int j = 0; j < kPerLane; ++j) {
      const int p = segment + j;
      if (p < uBlock.axis_size) {
        uOutput.data[base + p * uBlock.inner + inner_pos] =
            wide_add(segment_base, prefix[j]);
      }
    }

    carry = wide_add(carry, chunk_total);
    barrier();
  }
}
