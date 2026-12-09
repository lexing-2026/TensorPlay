#version 450 core
layout(std430) buffer;
layout(set = 0, binding = 0) buffer restrict writeonly Output { uint data[]; } dst;
layout(set = 0, binding = 1) buffer restrict readonly Input { uvec2 data[]; } src;
layout(set = 0, binding = 2) uniform highp restrict Block {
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
shared uvec2 tile_value[2048];
shared uint tile_pos[2048];

/*
 * Tile sort over 64-bit codes kept in linear storage.  A code owns a pair of
 * words, so the shared tile keeps the pair and the position side by side and
 * compares the pair as one signed number: the high word decides whenever the
 * two differ, and the low word breaks the tie inside one high word.  Two codes
 * that agree on every bit fall back to the position that arrived, which is the
 * stable order the narrower payloads already use.
 */
bool precedes(uvec2 a, uint ap, uvec2 b, uint bp) {
  if (ap == 0xffffffffu) return false;
  if (bp == 0xffffffffu) return true;
  if (a.y != b.y) return uBlock.descending != 0 ? int(a.y) > int(b.y)
                                               : int(a.y) < int(b.y);
  if (a.x != b.x) return uBlock.descending != 0 ? a.x > b.x : a.x < b.x;
  return ap < bp;
}

void main() {
  int row = int(gl_WorkGroupID.y);
  int tile = int(gl_WorkGroupID.x);
  int lane = int(gl_LocalInvocationID.x);
  int base = tile * 2048;
  for (int i = lane; i < 2048; i += 256) {
    int index = base + i;
    uvec2 value = uvec2(0u, 0u);
    uint pos = 0xffffffffu;
    if (index < uBlock.axis_size) {
      int lin = row / uBlock.inner * (uBlock.axis_size * uBlock.inner) +
          index * uBlock.inner + row % uBlock.inner;
      value = src.data[lin];
      pos = uint(index);
    }
    tile_value[i] = value;
    tile_pos[i] = pos;
  }
  barrier();
  int tile_size = 1;
  while (tile_size < min(2048, uBlock.axis_size - base)) tile_size *= 2;
  for (int width = 2; width <= tile_size; width *= 2) {
    for (int stride = width / 2; stride > 0; stride /= 2) {
      for (int i = lane; i < tile_size; i += 256) {
        int partner = i ^ stride;
        if (partner > i) {
          uvec2 a = tile_value[i];
          uint ap = tile_pos[i];
          uvec2 b = tile_value[partner];
          uint bp = tile_pos[partner];
          bool swap_pair = (i & width) == 0 ? precedes(b, bp, a, ap)
                                            : precedes(a, ap, b, bp);
          if (swap_pair) {
            tile_value[i] = b;
            tile_pos[i] = bp;
            tile_value[partner] = a;
            tile_pos[partner] = ap;
          }
        }
      }
      barrier();
    }
  }
  for (int i = lane; i < 2048 && base + i < uBlock.axis_size; i += 256) {
    int record = (row * uBlock.axis_size + base + i) * 3;
    dst.data[record] = tile_value[i].x;
    dst.data[record + 1] = tile_value[i].y;
    dst.data[record + 2] = tile_pos[i];
  }
}
