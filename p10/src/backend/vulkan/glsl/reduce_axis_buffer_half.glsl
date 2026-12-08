#version 450 core
// clang-format off
#define PRECISION ${PRECISION}
#define FORMAT ${FORMAT}

#define MODE ${MODE}
// clang-format on

layout(std430) buffer;

/*
 * Single-axis sum/mean/variance reduction over a half-precision linear payload.
 * Two adjacent elements share one 32-bit word, so a workgroup owns one output
 * word: its lower 128 lanes walk the first sort row and its upper 128 lanes the
 * second, and each half folds its lane totals through a shared-memory tree of
 * its own.  The two answers then leave together in the one word the reduced
 * layout allots them, which keeps every output write free of read-modify-write:
 * neighbouring rows of the output are neighbouring halves of a word, and a
 * lane that rewrote one half alone would have to read the other back first.
 *
 * Rows are addressed by element, exactly as the float builds do; `inner`,
 * `axis_size` and `total` all count elements, not words.  The last word of an
 * odd row count repeats the final row in its high lane, which no reader ever
 * reaches because the reduced extent stops before it.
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
  int correction;
  float scale;
}
uBlock;

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

const int kLanes = 256;
const int kRowLanes = 128;
shared float s_acc[kLanes];
// clang-format off
$if MODE == 1:
  shared float s_sq[kLanes];
// clang-format on

float element_at(const in int index) {
  const vec2 pair = unpackHalf2x16(uInput.data[index >> 1]);
  return (index & 1) == 0 ? pair.x : pair.y;
}

float reduced(const in float acc, const in float sq) {
  // clang-format off
  $if MODE == 1:
    const float mean = acc / float(uBlock.axis_size);
    return (sq / float(uBlock.axis_size) - mean * mean) *
        float(uBlock.axis_size) /
        float(max(uBlock.axis_size - uBlock.correction, 1));
  $else:
    return acc * uBlock.scale;
  // clang-format on
}

void main() {
  const int word = int(gl_WorkGroupID.x);
  const int first = 2 * word;
  if (first >= uBlock.rows) {
    return;
  }
  const int second = min(first + 1, uBlock.rows - 1);

  // The lower half of the workgroup owns the first row of the pair and the
  // upper half the second, so each row still has 128 lanes walking its axis.
  const int tid = int(gl_LocalInvocationIndex);
  const int row = (tid < kRowLanes) ? first : second;
  const int lane = tid & (kRowLanes - 1);

  const int outer = row / uBlock.inner;
  const int inner_pos = row - outer * uBlock.inner;
  const int base = outer * (uBlock.axis_size * uBlock.inner);
  // A row grid that tiles the payload in fixed chunks can end past its last
  // element, so the walk stops at the element count instead of at the tile
  // size.
  const int count = min(uBlock.axis_size, uBlock.total - base);

  float acc = 0.0;
  // clang-format off
  $if MODE == 1:
    float sq = 0.0;
  // clang-format on
  for (int i = lane; i < count; i += kRowLanes) {
    const float v = element_at(base + i * uBlock.inner + inner_pos);
    acc += v;
    // clang-format off
    $if MODE == 1:
      sq += v * v;
    // clang-format on
  }

  s_acc[tid] = acc;
  // clang-format off
  $if MODE == 1:
    s_sq[tid] = sq;
  // clang-format on
  barrier();

  // Both halves reduce at once, each over its own 128 lanes.
  for (int stride = kRowLanes / 2; stride > 0; stride >>= 1) {
    if (lane < stride) {
      s_acc[tid] += s_acc[tid + stride];
      // clang-format off
      $if MODE == 1:
        s_sq[tid] += s_sq[tid + stride];
      // clang-format on
    }
    barrier();
  }

  if (tid == 0) {
    // clang-format off
    $if MODE == 1:
      uOutput.data[word] = packHalf2x16(
          vec2(reduced(s_acc[0], s_sq[0]),
               reduced(s_acc[kRowLanes], s_sq[kRowLanes])));
    $else:
      uOutput.data[word] = packHalf2x16(
          vec2(reduced(s_acc[0], 0.0), reduced(s_acc[kRowLanes], 0.0)));
    // clang-format on
  }
}
