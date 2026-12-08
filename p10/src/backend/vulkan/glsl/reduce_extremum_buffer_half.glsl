#version 450 core
// clang-format off
#define PRECISION ${PRECISION}
#define FORMAT ${FORMAT}

#define GREATER ${GREATER}
// clang-format on

layout(std430) buffer;

/*
 * Single-axis extremum reduction over a half-precision linear payload.  Two
 * adjacent rows share one 32-bit word, so a workgroup owns one output word:
 * its lower 128 lanes walk the first sort row and its upper 128 lanes the
 * second, and each half folds its lane winners through a shared-memory tree of
 * its own.  The two answers then leave together in the one word the reduced
 * layout allots them, which keeps every output write free of
 * read-modify-write.
 *
 * Rows are addressed by element, exactly as the float builds do; `inner`,
 * `axis_size` and `total` all count elements, not words.  Shapes whose reduced
 * axis is contiguous therefore read consecutive words, and every lane carries
 * part of its row instead of one lane carrying all of it.  `total` bounds the
 * walk so a tile grid that does not divide the payload evenly cannot read past
 * the last element.  A tail row that repeats the final row is walked anyway;
 * no reader reaches its answer.
 *
 * Comparisons are strict, keeping the first occurrence when several elements
 * tie.  A lane that is not a number wins the row and nothing displaces it
 * afterwards, so both ends of a range name it.  The winner is folded in single
 * precision and narrowed once at the store.
 */
layout(set = 0, binding = 0) buffer PRECISION restrict writeonly Output {
  uint data[];
}
uOutput;
layout(set = 0, binding = 1) buffer PRECISION restrict readonly Input {
  uint data[];
}
uInput;
layout(set = 0, binding = 2) uniform PRECISION restrict Block {
  int axis_size;
  int inner;
  int rows;
  int total;
  int fill;
  int fill1;
}
uBlock;

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

const int kLanes = 256;
const int kRowLanes = 128;
shared float s_win[kLanes];

float element_at(const in int index) {
  const vec2 pair = unpackHalf2x16(uInput.data[index >> 1]);
  return (index & 1) == 0 ? pair.x : pair.y;
}

// True when `candidate` should replace `held`.  A not-a-number candidate wins
// outright; the caller keeps the fold from leaving a not-a-number behind.
bool displaces(const float candidate, const float held) {
  // clang-format off
  $if GREATER == 1:
    return isnan(candidate) || candidate > held;
  $else:
    return isnan(candidate) || candidate < held;
  // clang-format on
}

void main() {
  const int word = int(gl_WorkGroupID.x);
  const int first = 2 * word;
  if (first >= uBlock.rows) {
    return;
  }
  // An odd row count repeats the final row in the tail lane; the reduced
  // extent stops before it, so nothing reads it.
  const int second = min(first + 1, uBlock.rows - 1);

  // The lower half of the workgroup owns the first row of the pair and the
  // upper half the second, so each row still has 128 lanes walking its axis.
  const int tid = int(gl_LocalInvocationIndex);
  const int row = (tid < kRowLanes) ? first : second;
  const int lane = tid & (kRowLanes - 1);

  const int outer = row / uBlock.inner;
  const int inner_pos = row - outer * uBlock.inner;
  const int base = outer * (uBlock.axis_size * uBlock.inner);
  const int count = min(uBlock.axis_size, uBlock.total - base);

  // Both ends of the range are absorbing, so every lane may start from the
  // same end without asking which positions it will visit.
  // clang-format off
  $if GREATER == 1:
    float best = uintBitsToFloat(0xFF800000u);
  $else:
    float best = uintBitsToFloat(0x7F800000u);
  // clang-format on
  for (int i = lane; i < count; i += kRowLanes) {
    const float value = element_at(base + i * uBlock.inner + inner_pos);
    if (!isnan(best) && displaces(value, best)) {
      best = value;
    }
  }

  s_win[tid] = best;
  barrier();

  // Both halves reduce at once, each over its own 128 lanes.
  for (int stride = kRowLanes / 2; stride > 0; stride >>= 1) {
    if (lane < stride) {
      const float other = s_win[tid + stride];
      if (!isnan(s_win[tid]) && displaces(other, s_win[tid])) {
        s_win[tid] = other;
      }
    }
    barrier();
  }

  if (tid == 0) {
    uOutput.data[word] =
        packHalf2x16(vec2(s_win[0], s_win[kRowLanes]));
  }
}
