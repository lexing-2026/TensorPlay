#version 450 core
layout(std430) buffer;
layout(set = 0, binding = 0) buffer restrict writeonly Values { uvec2 data[]; } values;
layout(set = 0, binding = 1) buffer restrict writeonly IndexBuffer { int data[]; } indices;
layout(set = 0, binding = 2) buffer restrict readonly Input { uint data[]; } src;
layout(set = 0, binding = 3) uniform highp restrict Block {
  ivec4 in_sizes;
  ivec4 out_sizes;
  int axis_size;
  int inner;
  int rows;
  int tiles;
  int descending;
  int run;
  int count;
  int start;
} uBlock;

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

/*
 * Final gather for 64-bit codes kept in linear storage.  Every invocation
 * writes one whole code plus the position it came from, so a 64-bit payload
 * never splits a write across two invocations.
 */
void main() {
  int lin = int(gl_GlobalInvocationID.x);
  if (lin >= uBlock.out_sizes.x * uBlock.out_sizes.y * uBlock.out_sizes.z *
          uBlock.out_sizes.w) {
    return;
  }
  int outer = lin / (uBlock.count * uBlock.inner);
  int rem = lin - outer * (uBlock.count * uBlock.inner);
  int slot = rem / uBlock.inner;
  int inner_pos = rem - slot * uBlock.inner;
  int row = outer * uBlock.inner + inner_pos;
  int record = (row * uBlock.axis_size + slot + uBlock.start) * 3;
  values.data[lin] = uvec2(src.data[record], src.data[record + 1]);
  indices.data[lin] = int(src.data[record + 2]);
}
