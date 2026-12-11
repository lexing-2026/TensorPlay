"""Copying a transposed source into a float32 destination of another dtype.

The transpose tiles move whole four-byte or two-byte packets, so they are only
valid when both sides share the element width and the value needs no
conversion.  A float32 destination fed from an integer or half source must
convert through the elementwise lane instead; reading the source bytes as
floats yields denormal noise rather than the source values.
"""

import numpy as np
import pytest

import tensorplay as tp

pytestmark = pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")


SOURCES = [
    ("i32", tp.int32, np.int32),
    ("i16", tp.int16, np.int16),
    ("f16", tp.float16, np.float16),
    ("f64", tp.float64, np.float64),
]


def _values(rows, cols):
    grid = np.arange(rows * cols, dtype=np.float64).reshape(rows, cols)
    return (grid % 97.0) - 48.0


@pytest.mark.parametrize("dst_dtype", [tp.float32], ids=["f32"])
@pytest.mark.parametrize("src_name,src_dtype,src_np", SOURCES,
                         ids=[name for name, _, _ in SOURCES])
def test_transposed_source_converts_on_copy(src_name, src_dtype, src_np, dst_dtype):
    values = _values(256, 256)
    src = tp.tensor(values.astype(src_np), dtype=src_dtype).cuda()
    out = tp.empty((256, 256), dtype=dst_dtype, device=src.device)
    out.copy_(src.t())
    expected = values.astype(src_np).T.astype(np.float32)
    np.testing.assert_array_equal(out.cpu().numpy(), expected)


@pytest.mark.parametrize("rows,cols", [(64, 48), (255, 255), (256, 256), (257, 300)])
def test_transposed_integer_copy_converts_at_every_extent(rows, cols):
    values = _values(rows, cols)
    src = tp.tensor(values.astype(np.int32), dtype=tp.int32).cuda()
    out = tp.empty((cols, rows), dtype=tp.float32, device=src.device)
    out.copy_(src.t())
    np.testing.assert_array_equal(out.cpu().numpy(),
                                  values.astype(np.int32).T.astype(np.float32))


def test_batched_transposed_integer_copy_converts():
    values = np.stack([_values(256, 256), _values(256, 256)[::-1]])
    src = tp.tensor(values.astype(np.int32), dtype=tp.int32).cuda()
    out = tp.empty((2, 256, 256), dtype=tp.float32, device=src.device)
    out.copy_(src.transpose(1, 2))
    np.testing.assert_array_equal(out.cpu().numpy(),
                                  values.astype(np.int32).transpose(0, 2, 1))


def test_same_dtype_float_transpose_still_moves_packets():
    values = _values(512, 512)
    src = tp.tensor(values, dtype=tp.float32).cuda()
    out = tp.empty((512, 512), dtype=tp.float32, device=src.device)
    out.copy_(src.t())
    np.testing.assert_array_equal(out.cpu().numpy(), values.T.astype(np.float32))
