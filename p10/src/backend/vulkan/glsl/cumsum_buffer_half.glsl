#version 450 core
// clang-format off
#define PRECISION ${PRECISION}
// clang-format on

layout(std430) buffer;

// Half variant of the linear inclusive prefix sum: the payload packs two 16-bit
// lanes per word.  Two flat neighbours can belong to different scan rows, so
// each pass owns one field of every word: the walk computes the whole prefix as
// usual but stores only the positions whose flat index falls in that pass's
// field, and the two passes together fill every field exactly once.
//
// A workgroup owns one scan row and splits it into chunks; every lane owns four
// consecutive positions of a chunk, folds them into a segment prefix in single
// precision, the workgroup scans the segment totals across the lanes, and each
// lane writes its positions offset by the sum of everything before them.
layout(set = 0, binding = 0) buffer PRECISION restrict Output {
  uint data[];
}
uOutput;
layout(set = 0, binding = 1) buffer PRECISION restrict readonly Input {
  uint data[];
}
uInput;
layout(set = 0, binding = 2) uniform PRECISION restrict Block {
  // Length of the scanned axis
  int axis_size;
  // Element count of the trailing dimensions
  int inner;
  // Scan rows, one per (leading block, inner position) pair
  int rows;
  // Word lane this pass owns: 0 fills the low field, 1 the high one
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

    float prefix[kPerLane];
    for (int j = 0; j < kPerLane; ++j) {
      const int p = segment + j;
      float v = 0.0;
      if (p < uBlock.axis_size) {
        const uint index = uint(base + p * uBlock.inner + inner_pos);
        v = unpackHalf2x16(uInput.data[index >> 1u])[index & 1u];
      }
      prefix[j] = j == 0 ? v : prefix[j - 1] + v;
    }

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
      if (p >= uBlock.axis_size) {
        break;
      }
      const uint index = uint(base + p * uBlock.inner + inner_pos);
      if (int(index & 1u) != uBlock.word_lane) {
        continue;
      }
      // Read-modify-write keeps the neighbouring field: the other pass owns it.
      const uint shift = (index & 1u) * 16u;
      const uint word = uOutput.data[index >> 1u];
      uOutput.data[index >> 1u] = (word & ~(0xffffu << shift)) |
          ((packHalf2x16(vec2(segment_base + prefix[j], 0.0)) & 0xffffu)
           << shift);
    }

    carry += chunk_total;
    barrier();
  }
}
