#version 450 core
// clang-format off
#define PRECISION ${PRECISION}
#define PAD_MODE ${PAD_MODE}
// clang-format on

layout(std430) buffer;

layout(set = 0, binding = 0) buffer PRECISION restrict writeonly Output {
  vec4 data[];
}
uOutput;
layout(set = 0, binding = 1) buffer PRECISION restrict readonly Input {
  vec4 data[];
}
uInput;
layout(set = 0, binding = 2) uniform PRECISION restrict Block {
  // Shapes of the gradient being read and of the gradient being written, as
  // (outer, d1, d2, d3); only the folded axis differs between them.
  ivec4 cur_sizes;
  ivec4 new_sizes;
  // (left, right) padding of the folded axis.
  ivec2 space;
  // The folded trailing axis: 1, 2 or 3.  The axes above the padded ones are
  // folded into the leading slot, which no fold ever touches.
  int axis;
  // Extent of the original operand along the folded axis.
  int src_size;
  // Elements of the gradient being written.
  int total;
  int fill;
}
uBlock;

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

/*
 * The adjoint of the coordinate map for one axis: every padded position that
 * repeats a source element contributes its gradient to that element, so the
 * walk starts from the source side and gathers the positions that name it.
 * Neither edge repeats more than one turn of the source, which keeps the
 * positions finite and the walk free of accumulation races.
 */
void main() {
  const uint slot = gl_GlobalInvocationID.x;
  const uint first = slot * 4u;
  if (first >= uint(uBlock.total)) {
    return;
  }

  const int cur3 = uBlock.cur_sizes.w;
  const int cur2 = uBlock.cur_sizes.z;
  const int cur1 = uBlock.cur_sizes.y;
  const int outer_size = uBlock.cur_sizes.x;
  const int new3 = uBlock.new_sizes.w;
  const int new2 = uBlock.new_sizes.z;
  const int new1 = uBlock.new_sizes.y;

  const int stride3 = 1;
  const int stride2 = cur3;
  const int stride1 = cur3 * cur2;
  const int stride0 = cur3 * cur2 * cur1;

  const int axis = uBlock.axis;
  const int stride = axis == 1 ? stride1 : (axis == 2 ? stride2 : stride3);
  const int dst_size = axis == 1 ? cur1 : (axis == 2 ? cur2 : cur3);
  const int left = uBlock.space.x;
  const int right = uBlock.space.y;
  const int size = uBlock.src_size;

  float held[4];
  for (uint lane = 0u; lane < 4u; ++lane) {
    held[lane] = 0.0f;
  }
  for (uint lane = 0u; lane < 4u; ++lane) {
    const uint element = first + lane;
    if (element >= uint(uBlock.total)) {
      break;
    }
    int rest = int(element);
    const int q3 = rest % new3;
    rest /= new3;
    const int q2 = rest % new2;
    rest /= new2;
    const int q1 = rest % new1;
    rest /= new1;
    const int outer = rest;
    if (outer >= outer_size) {
      break;
    }

    // The folded coordinate is the source element this lane owns; the other
    // axes keep the position they hold in both shapes.
    int base = outer * stride0;
    if (axis != 1) {
      base += q1 * stride1;
    }
    if (axis != 2) {
      base += q2 * stride2;
    }
    if (axis != 3) {
      base += q3 * stride3;
    }

    // The interior position of this element, plus the edge positions that
    // repeat it.  A coordinate the padding cropped away has no interior
    // position, so the range test decides instead of the sign of the pad.
    float sum = 0.0f;
    const int own = (axis == 1 ? q1 : (axis == 2 ? q2 : q3));
    // clang-format off
    $if PAD_MODE == 0:
      // Mirror: one plain position in the interior and one on each side.
      if (own + left >= 0 && own + left < dst_size) {
        sum += uInput.data[uint(base + (own + left) * stride) >> 2u]
                       [uint(base + (own + left) * stride) & 3u];
      }
      if (own > 0) {
        const int q = left - own;
        if (q >= 0) {
          sum += uInput.data[uint(base + q * stride) >> 2u]
                         [uint(base + q * stride) & 3u];
        }
      }
      if (own <= size - 2) {
        const int q = left + 2 * size - 2 - own;
        if (q < dst_size) {
          sum += uInput.data[uint(base + q * stride) >> 2u]
                         [uint(base + q * stride) & 3u];
        }
      }
    $elif PAD_MODE == 1:
      // Hold: the interior position plus the runs that both edges repeat.
      if (own + left >= 0 && own + left < dst_size) {
        sum += uInput.data[uint(base + (own + left) * stride) >> 2u]
                       [uint(base + (own + left) * stride) & 3u];
      }
      if (own == 0) {
        for (int q = 0; q < left; ++q) {
          sum += uInput.data[uint(base + q * stride) >> 2u]
                         [uint(base + q * stride) & 3u];
        }
      }
      if (own == size - 1) {
        for (int q = left + size; q < dst_size; ++q) {
          sum += uInput.data[uint(base + q * stride) >> 2u]
                         [uint(base + q * stride) & 3u];
        }
      }
    $else:
      // Wrap: the interior position and at most one position from each turn.
      if (own + left >= 0 && own + left < dst_size) {
        sum += uInput.data[uint(base + (own + left) * stride) >> 2u]
                       [uint(base + (own + left) * stride) & 3u];
      }
      {
        const int q = left + own - size;
        if (q >= 0) {
          sum += uInput.data[uint(base + q * stride) >> 2u]
                         [uint(base + q * stride) & 3u];
        }
      }
      {
        const int q = left + size + own;
        if (q < dst_size) {
          sum += uInput.data[uint(base + q * stride) >> 2u]
                         [uint(base + q * stride) & 3u];
        }
      }
    // clang-format on
    held[lane] = sum;
  }

  vec4 word;
  for (uint lane = 0u; lane < 4u; ++lane) {
    word[lane] = held[lane];
  }
  uOutput.data[slot] = word;
}
