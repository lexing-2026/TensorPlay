#version 450 core
// clang-format off
#define PRECISION ${PRECISION}

#define LOG_MODE ${LOG_MODE}
// clang-format on

layout(std430) buffer;

/*
 * Normalizes a half-precision linear payload, given the row statistics the
 * previous pass released.  Two adjacent elements share one 32-bit word, so an
 * invocation owns one whole output word: it derives the row of each element,
 * takes that row's statistics, and packs both lanes into a single write.
 * Neighbouring elements belong to different rows whenever the normalized axis
 * is not the innermost one, so the rows are looked up per element rather than
 * once per walk.
 */
layout(set = 0, binding = 0) buffer PRECISION restrict writeonly Output {
  uint data[];
}
uOutput;
layout(set = 0, binding = 1) buffer PRECISION restrict readonly Input {
  uint data[];
}
uInput;
layout(set = 0, binding = 2) buffer PRECISION restrict readonly Stats {
  float data[];
}
uStats;
layout(set = 0, binding = 3) uniform PRECISION restrict Block {
  // Length of the normalized axis
  int axis_size;
  // Element count of the trailing dimensions
  int inner;
  // Normalized rows, one per (leading block, inner position) pair
  int rows;
  // Whether a lane owns a whole row (1) or one position of a row (0); the word
  // walk derives both rows of a word on its own, so the value is unused here
  int lane_along_inner;
}
uBlock;

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

float element_at(const in int index) {
  const vec2 pair = unpackHalf2x16(uInput.data[index >> 1]);
  return (index & 1) == 0 ? pair.x : pair.y;
}

// The normalized row an element belongs to: the outer block contributes the
// leading rows and the position inside the inner run picks one of them.
int row_of(const in int index) {
  const int outer = index / (uBlock.axis_size * uBlock.inner);
  const int rest = index - outer * (uBlock.axis_size * uBlock.inner);
  const int inner_pos = rest - (rest / uBlock.inner) * uBlock.inner;
  return outer * uBlock.inner + inner_pos;
}

float normalized(const in int index, const in float mx, const in float total) {
  const float shifted = element_at(index) - mx;
  // clang-format off
  $if LOG_MODE == 1:
    return shifted - log(total);
  $else:
    return exp(shifted) / total;
  // clang-format on
}

void main() {
  const int word = int(gl_GlobalInvocationID.x);
  const int elements = uBlock.rows * uBlock.axis_size;
  const int first = 2 * word;
  if (first >= elements) {
    return;
  }
  // An odd element count leaves the tail lane unused, so its value is never
  // read back.
  const int second = min(first + 1, elements - 1);

  const int row0 = row_of(first);
  const int row1 = row_of(second);
  const float mx0 = uStats.data[2 * row0];
  const float total0 = uStats.data[2 * row0 + 1];
  float mx1 = mx0;
  float total1 = total0;
  if (row1 != row0) {
    mx1 = uStats.data[2 * row1];
    total1 = uStats.data[2 * row1 + 1];
  }

  uOutput.data[word] = packHalf2x16(
      vec2(normalized(first, mx0, total0), normalized(second, mx1, total1)));
}
