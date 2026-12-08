#version 450 core
// clang-format off
#define PRECISION ${PRECISION}
#define FORMAT ${FORMAT}

#define GREATER ${GREATER}
// clang-format on

layout(std430) buffer;

/*
 * Single-axis extremum of a wide payload over linear storage.  One element
 * owns a pair of words, low one first, and a workgroup owns one row: the lanes
 * walk that row's axis together, lane `i` visiting axis positions `i`,
 * `i + 256`, ..., and the shared-memory tree folds the per-lane winners into
 * the element the row emits.  Shapes whose reduced axis is contiguous
 * therefore read consecutive pairs, and every lane of the workgroup carries
 * part of the row instead of one lane carrying all of it.  `total` bounds the
 * walk so a tile grid that does not divide the payload evenly cannot read past
 * the last element.  Comparisons are strict: the first of tied elements stays
 * the winner.
 *
 * Both ends of a signed count are absorbing, so every lane starts from the end
 * it folds toward.  The pair is ordered the way a signed number of twice its
 * width is, without carrying the fold in a wider register: bias the sign out
 * of the high word and compare the words from the top down.  A high word that
 * leads names the larger number, and two elements sharing a biased high word
 * are ordered by their low words.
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
shared uvec2 s_win[kLanes];

// True when `candidate` names a larger (or, for the lesser fold, smaller)
// count than `held`.  The high word carries the sign once biased, so it
// settles the order on its own and the low word only breaks a tie.
bool displaces(const uvec2 candidate, const uvec2 held) {
  const uint held_high = held.y ^ 0x80000000u;
  const uint other_high = candidate.y ^ 0x80000000u;
  // clang-format off
  $if GREATER == 1:
    return other_high > held_high ||
        (other_high == held_high && candidate.x > held.x);
  $else:
    return other_high < held_high ||
        (other_high == held_high && candidate.x < held.x);
  // clang-format on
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
  const int count = min(uBlock.axis_size, uBlock.total - base);

  // clang-format off
  $if GREATER == 1:
    uvec2 best = uvec2(0u, 0x80000000u);
  $else:
    uvec2 best = uvec2(0xFFFFFFFFu, 0x7FFFFFFFu);
  // clang-format on
  for (int i = tid; i < count; i += kLanes) {
    const uvec2 value = uInput.data[base + i * uBlock.inner + inner_pos];
    if (displaces(value, best)) {
      best = value;
    }
  }

  s_win[tid] = best;
  barrier();

  for (int stride = kLanes / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      const uvec2 other = s_win[tid + stride];
      if (displaces(other, s_win[tid])) {
        s_win[tid] = other;
      }
    }
    barrier();
  }

  if (tid == 0) {
    uOutput.data[row] = s_win[0];
  }
}
