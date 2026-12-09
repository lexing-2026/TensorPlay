#version 450 core
layout(std430) buffer;
layout(set = 0, binding = 0) buffer restrict writeonly Output { uint data[]; } dst;
layout(set = 0, binding = 1) buffer restrict readonly Input { uint data[]; } src;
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

/*
 * Merge pass over 64-bit records.  A record is three words: the low half, the
 * high half and the position the code arrived at, so the binary search that
 * ranks one record against a run compares the halves as one signed number.
 */
bool record_precedes(int a, int b) {
  int ap = int(src.data[a + 2]);
  if (ap == ~0) return false;
  int bp = int(src.data[b + 2]);
  if (bp == ~0) return true;
  int ah = int(src.data[a + 1]);
  int bh = int(src.data[b + 1]);
  if (ah != bh) return uBlock.descending != 0 ? ah > bh : ah < bh;
  uint al = src.data[a];
  uint bl = src.data[b];
  if (al != bl) return uBlock.descending != 0 ? al > bl : al < bl;
  return ap < bp;
}

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;
void main() {
  int index = int(gl_GlobalInvocationID.x);
  int row = int(gl_GlobalInvocationID.y);
  if (index >= uBlock.axis_size || row >= uBlock.rows) return;
  int pair_start = index / (2 * uBlock.run) * (2 * uBlock.run);
  int split = min(pair_start + uBlock.run, uBlock.axis_size);
  int end = min(split + uBlock.run, uBlock.axis_size);
  bool left = index < split;
  int other_start = left ? split : pair_start;
  int lo = other_start;
  int hi = left ? end : split;
  int row_offset = row * uBlock.axis_size * 3;
  while (lo < hi) {
    int mid = lo + (hi - lo) / 2;
    if (record_precedes(row_offset + mid * 3, row_offset + index * 3)) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  int rank = index - (left ? pair_start : split) + lo - other_start;
  int destination = row_offset + (pair_start + rank) * 3;
  int source = row_offset + index * 3;
  dst.data[destination] = src.data[source];
  dst.data[destination + 1] = src.data[source + 1];
  dst.data[destination + 2] = src.data[source + 2];
}
