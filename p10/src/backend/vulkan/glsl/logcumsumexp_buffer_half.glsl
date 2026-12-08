#version 450 core
// clang-format off
#define PRECISION ${PRECISION}
// clang-format on

layout(std430) buffer;

// Half variant of the linear log-sum-exp scan: the payload packs two 16-bit
// lanes per word, and the two lanes of a word can sit on neighbouring inner
// positions, which belong to different scan rows.  The scan therefore runs
// twice: a pass accumulates every row as usual but stores only the fields whose
// flat index falls in that pass's word lane, so each destination word is touched
// by exactly one invocation per pass.  The accumulator stays in single
// precision, which is the width the closed form is evaluated in.
//
// A workgroup owns one scan row and splits it into chunks, and every lane owns
// four consecutive positions of a chunk: the lane folds its own four positions
// into a segment value, the workgroup folds the segment values across the lanes,
// and every lane writes its positions with the value of everything up to and
// including them.  The chunk value carries into the next chunk.  A fold can
// carry no value at all, which keeps a lane past the axis out of the way and
// lets the first real position stand alone whatever it is.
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

struct Scan {
  float value;
  bool valid;
};

shared Scan s_scan[kLanes];

// ln(1 + t) for t in (0, 1].  The library offers no direct form, and adding
// one before the logarithm discards every bit of a small t, so the series
// carries the small range and the direct form handles the rest.
float log1p_of(float t) {
  if (t < 0.0625) {
    return t * (1.0 - t * (0.5 - t * (0.33333334 - t * (0.25 -
        t * (0.2 - t * 0.16666667)))));
  }
  return log(1.0 + t);
}

Scan absent_scan() {
  return Scan(0.0, false);
}

// The value of two folds, the second one being the later part of the row.  A
// non-number on either side makes the sum one, so the running value becomes one
// too and every later position of the row carries it.
Scan join_scan(const Scan earlier, const Scan later) {
  if (!later.valid) {
    return earlier;
  }
  if (!earlier.valid) {
    return later;
  }
  if (isnan(earlier.value) || isnan(later.value)) {
    return Scan(earlier.value + later.value, true);
  }
  const float lo = min(earlier.value, later.value);
  const float hi = max(earlier.value, later.value);
  return Scan(
      (lo != hi || !isinf(lo)) ? log1p_of(exp(lo - hi)) + hi : later.value,
      true);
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

  Scan carry = absent_scan();
  for (int chunk_start = 0; chunk_start < uBlock.axis_size;
       chunk_start += kChunk) {
    const int segment = chunk_start + tid * kPerLane;

    Scan prefix[kPerLane];
    Scan running = absent_scan();
    for (int j = 0; j < kPerLane; ++j) {
      const int p = segment + j;
      if (p < uBlock.axis_size) {
        const uint slot = uint(base + p * uBlock.inner + inner_pos);
        running = join_scan(
            running,
            Scan(unpackHalf2x16(uInput.data[slot >> 1u])[slot & 1u], true));
      }
      prefix[j] = running;
    }

    s_scan[tid] = running;
    barrier();
    for (int stride = 1; stride < kLanes; stride <<= 1) {
      const Scan previous =
          tid >= stride ? s_scan[tid - stride] : absent_scan();
      barrier();
      s_scan[tid] = join_scan(previous, s_scan[tid]);
      barrier();
    }
    const Scan segment_base =
        tid == 0 ? carry : join_scan(carry, s_scan[tid - 1]);
    const Scan chunk_total = s_scan[kLanes - 1];

    for (int j = 0; j < kPerLane; ++j) {
      const int p = segment + j;
      if (p >= uBlock.axis_size) {
        break;
      }
      const uint slot = uint(base + p * uBlock.inner + inner_pos);
      if (int(slot & 1u) != uBlock.word_lane) {
        continue;
      }
      // Read-modify-write keeps the neighbouring field: the other pass owns it.
      const float value = join_scan(segment_base, prefix[j]).value;
      const uint shift = (slot & 1u) * 16u;
      const uint word = uOutput.data[slot >> 1u];
      uOutput.data[slot >> 1u] = (word & ~(0xffffu << shift)) |
          ((packHalf2x16(vec2(value, 0.0)) & 0xffffu) << shift);
    }

    carry = join_scan(carry, chunk_total);
    barrier();
  }
}
