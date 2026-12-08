#version 450 core
// clang-format off
#define PRECISION ${PRECISION}

#define LOG_MODE ${LOG_MODE}
// clang-format on

layout(std430) buffer;

/*
 * Normalizes every position of a row softmax over linear storage, given the
 * row statistics the previous pass released.  The pass reads the payload once
 * and writes the result once, so a long axis no longer costs one full row per
 * output position.
 *
 * Two mappings share the shader, mirroring the statistics pass:
 *
 *  - the axis mapping gives one workgroup one row and lets its 256 lanes
 *    stride along the axis;
 *  - the row mapping gives one lane one row and lets the workgroup cover 256
 *    consecutive rows, whose positions are adjacent in memory.
 */
layout(set = 0, binding = 0) buffer PRECISION restrict writeonly Output {
  float data[];
}
uOutput;
layout(set = 0, binding = 1) buffer PRECISION restrict readonly Input {
  float data[];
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
  // Whether a lane owns a whole row (1) or one position of a row (0)
  int lane_along_inner;
}
uBlock;

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

float normalized(const in float value, const in float mx, const in float total) {
  const float shifted = value - mx;
  // clang-format off
  $if LOG_MODE == 1:
    return shifted - log(total);
  $else:
    return exp(shifted) / total;
  // clang-format on
}

void main() {
  const int tid = int(gl_LocalInvocationIndex);
  if (uBlock.lane_along_inner != 0) {
    const int row = int(gl_GlobalInvocationID.x);
    if (row >= uBlock.rows) {
      return;
    }
    const int outer = row / uBlock.inner;
    const int inner_pos = row - outer * uBlock.inner;
    const int base = outer * (uBlock.axis_size * uBlock.inner);
    const float mx = uStats.data[2 * row];
    const float total = uStats.data[2 * row + 1];
    for (int i = 0; i < uBlock.axis_size; ++i) {
      const int index = base + i * uBlock.inner + inner_pos;
      uOutput.data[index] = normalized(uInput.data[index], mx, total);
    }
    return;
  }

  const int row = int(gl_WorkGroupID.x);
  if (row >= uBlock.rows) {
    return;
  }
  const int outer = row / uBlock.inner;
  const int inner_pos = row - outer * uBlock.inner;
  const int base = outer * (uBlock.axis_size * uBlock.inner);
  const float mx = uStats.data[2 * row];
  const float total = uStats.data[2 * row + 1];
  for (int i = tid; i < uBlock.axis_size; i += 256) {
    const int index = base + i * uBlock.inner + inner_pos;
    uOutput.data[index] = normalized(uInput.data[index], mx, total);
  }
}
