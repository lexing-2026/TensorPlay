#version 450 core
// clang-format off
#define PRECISION ${PRECISION}
// clang-format on

layout(std430) buffer;

/*
 * Inclusive log-sum-exp scan along one axis over linear storage.  A workgroup
 * owns one scan row and splits it into chunks, and every lane owns four
 * consecutive positions of a chunk: the lane folds its own four positions into a
 * segment value, the workgroup folds the segment values across the lanes, and
 * every lane writes its positions with the value of everything up to and
 * including them.  The chunk value carries into the next chunk, so the walk is
 * serial only across chunks while 256 lanes carry each chunk together.
 *
 * The fold is the stable closed form of the sum of two exponentiated values, so
 * the running logarithm never forms an unrepresentable intermediate and the
 * result does not depend on how the row is split across lanes.  A fold can carry
 * no value at all, which is how a lane that has not reached the axis or a
 * position past it stays out of the way: the first real position then stands
 * alone whatever it is, so a non-number leads the row instead of being folded
 * against a fill value.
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
        running = join_scan(
            running,
            Scan(uInput.data[base + p * uBlock.inner + inner_pos], true));
      }
      prefix[j] = running;
    }

    // Inclusive fold of the per-lane segment values, which is both the value
    // every segment inherits and the carry the next chunk continues.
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
      if (p < uBlock.axis_size) {
        uOutput.data[base + p * uBlock.inner + inner_pos] =
            join_scan(segment_base, prefix[j]).value;
      }
    }

    carry = join_scan(carry, chunk_total);
    // The shared values above are read before the writes, but lanes reach the
    // next chunk's store at different times; the barrier keeps a fast lane from
    // overwriting a value a slow lane has not read yet.
    barrier();
  }
}
