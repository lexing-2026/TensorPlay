#version 450 core

layout(std430) buffer;

// Buffer-to-buffer in-place scatter of whole rows for a payload whose element
// fills a pair of words.  The destination flattens to planes x rows x width,
// so one invocation copies one element of a source row into the destination
// row the index list names; the same list applies to every plane.  Each
// destination element is written whole, so a row that no code names keeps the
// value it arrived with.
layout(set = 0, binding = 0) buffer restrict Self {
  uvec2 data[];
}
uSelf;
layout(set = 0, binding = 1) buffer restrict readonly Source {
  uvec2 data[];
}
uSource;
layout(set = 0, binding = 2) buffer restrict readonly Indices {
  int data[];
}
uIndices;
layout(set = 0, binding = 3) uniform restrict Block {
  int planes;  // elements of the payload above the scattered axis
  int n_idx;   // rows of the source and entries of the index list
  int width;   // features per row: the axes below the scattered one
  int rows;    // rows the destination offers along the scattered axis
}
uBlock;

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

void main() {
  const uint width = uint(uBlock.width);
  const uint idx = gl_GlobalInvocationID.x;
  const uint total = uint(uBlock.planes) * uint(uBlock.n_idx) * width;
  if (idx >= total) {
    return;
  }

  const uint plane = idx / (uint(uBlock.n_idx) * width);
  const uint rem = idx % (uint(uBlock.n_idx) * width);
  const uint r = rem / width;
  const uint f = rem % width;

  const int dest_row = uIndices.data[r];
  // A code naming no destination row writes nothing, so an out-of-range
  // scatter never touches memory it does not own.
  if (dest_row < 0 || dest_row >= uBlock.rows) {
    return;
  }

  const uint src = (plane * uint(uBlock.n_idx) + r) * width + f;
  const uint dst = (plane * uint(uBlock.rows) + uint(dest_row)) * width + f;
  uSelf.data[dst] = uSource.data[src];
}
