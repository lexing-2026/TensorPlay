"""Reading tensors from raw files.

``from_file`` has two modes.  The private mode reads the leading bytes into
fresh storage, so later writes to the tensor stay in memory.  The shared mode
maps the file and every write reaches it.  The suite pins both contracts,
the dtype reinterpretation rule, and the argument validation.
"""

import numpy as np
import pytest

import tensorplay as tp


def _write(path, array):
    np.asarray(array).tofile(path)
    return str(path)


def _from_numpy(tensor):
    return tensor.detach().cpu().numpy()


def test_private_read_matches_the_file(tmp_path):
    path = _write(tmp_path / "data.bin", np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))

    tensor = tp.from_file(path, shared=False, size=4, dtype=tp.float32)

    assert tensor.shape == (4,)
    assert tensor.dtype == tp.float32
    np.testing.assert_array_equal(_from_numpy(tensor), [1.0, 2.0, 3.0, 4.0])


def test_private_read_does_not_write_back(tmp_path):
    path = _write(tmp_path / "data.bin", np.array([1.0, 2.0], dtype=np.float32))

    tensor = tp.from_file(path, shared=False, size=2, dtype=tp.float32)
    tensor[0] = 9.0

    np.testing.assert_array_equal(np.fromfile(path, dtype=np.float32), [1.0, 2.0])


def test_shared_read_matches_the_file(tmp_path):
    path = _write(tmp_path / "data.bin", np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))

    tensor = tp.from_file(path, shared=True, size=4, dtype=tp.float32)

    assert tensor.shape == (4,)
    np.testing.assert_array_equal(_from_numpy(tensor), [1.0, 2.0, 3.0, 4.0])


def test_shared_write_reaches_the_file(tmp_path):
    path = _write(tmp_path / "data.bin", np.array([1.0, 2.0, 3.0], dtype=np.float32))

    tensor = tp.from_file(path, shared=True, size=3, dtype=tp.float32)
    tensor[1] = -7.0

    np.testing.assert_array_equal(np.fromfile(path, dtype=np.float32), [1.0, -7.0, 3.0])


def test_shared_write_through_a_view_reaches_the_file(tmp_path):
    path = _write(tmp_path / "data.bin", np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))

    tensor = tp.from_file(path, shared=True, size=4, dtype=tp.float32)
    tensor[1:3] = tp.tensor([5.0, 6.0])

    np.testing.assert_array_equal(np.fromfile(path, dtype=np.float32), [1.0, 5.0, 6.0, 4.0])


def test_shared_read_sees_an_outside_write(tmp_path):
    path = _write(tmp_path / "data.bin", np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
    tensor = tp.from_file(path, shared=True, size=4, dtype=tp.float32)

    with open(path, "r+b") as stream:
        stream.seek(0)
        stream.write(np.array([8.0], dtype=np.float32).tobytes())

    np.testing.assert_array_equal(_from_numpy(tensor), [8.0, 2.0, 3.0, 4.0])


def test_a_size_smaller_than_the_file_reads_only_the_leading_elements(tmp_path):
    path = _write(tmp_path / "data.bin", np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))

    tensor = tp.from_file(path, shared=False, size=2, dtype=tp.float32)

    np.testing.assert_array_equal(_from_numpy(tensor), [1.0, 2.0])


def test_the_requested_dtype_reinterprets_the_bytes(tmp_path):
    path = _write(tmp_path / "data.bin", np.array([1, 2, 3], dtype=np.int32))

    tensor = tp.from_file(path, shared=False, size=3, dtype=tp.float32)

    # The same bytes, read as tiny floats rather than converted integers.
    expected = np.array([1, 2, 3], dtype=np.int32).view(np.float32)
    np.testing.assert_array_equal(_from_numpy(tensor), expected)


def test_a_wide_dtype_reads_the_paired_words(tmp_path):
    path = _write(tmp_path / "data.bin", np.array([1.0, 2.0], dtype=np.float64))

    tensor = tp.from_file(path, shared=False, size=2, dtype=tp.float64)

    assert tensor.dtype == tp.float64
    np.testing.assert_array_equal(_from_numpy(tensor), [1.0, 2.0])


def test_the_default_dtype_is_used_when_none_is_named(tmp_path):
    path = _write(tmp_path / "data.bin", np.array([1.0, 2.0], dtype=np.float32))

    tensor = tp.from_file(path, shared=False, size=2)

    assert tensor.dtype == tp.get_default_dtype()


def test_an_omitted_size_gives_an_empty_tensor(tmp_path):
    path = _write(tmp_path / "data.bin", np.array([1.0, 2.0], dtype=np.float32))

    tensor = tp.from_file(path, shared=False, dtype=tp.float32)

    assert tensor.shape == (0,)
    assert tensor.numel() == 0


def test_reading_past_the_end_is_rejected(tmp_path):
    path = _write(tmp_path / "data.bin", np.array([1.0, 2.0], dtype=np.float32))

    with pytest.raises(RuntimeError):
        tp.from_file(path, shared=False, size=100, dtype=tp.float32)


def test_reading_past_the_end_is_rejected_for_shared_mappings(tmp_path):
    path = _write(tmp_path / "data.bin", np.array([1.0, 2.0], dtype=np.float32))

    with pytest.raises(RuntimeError):
        tp.from_file(path, shared=True, size=100, dtype=tp.float32)


def test_a_negative_size_is_rejected(tmp_path):
    path = _write(tmp_path / "data.bin", np.array([1.0, 2.0], dtype=np.float32))

    with pytest.raises(RuntimeError):
        tp.from_file(path, shared=False, size=-1, dtype=tp.float32)


def test_a_missing_file_is_reported(tmp_path):
    with pytest.raises(RuntimeError):
        tp.from_file(str(tmp_path / "missing.bin"), shared=False, size=1, dtype=tp.float32)


def test_a_missing_file_is_reported_for_shared_mappings(tmp_path):
    with pytest.raises(RuntimeError):
        tp.from_file(str(tmp_path / "missing.bin"), shared=True, size=1, dtype=tp.float32)


def test_pinned_output_is_rejected(tmp_path):
    path = _write(tmp_path / "data.bin", np.array([1.0], dtype=np.float32))

    with pytest.raises(RuntimeError):
        tp.from_file(path, shared=False, size=1, dtype=tp.float32, pin_memory=True)


def test_the_out_variant_fills_the_destination(tmp_path):
    path = _write(tmp_path / "data.bin", np.array([1.0, 2.0, 3.0], dtype=np.float32))
    destination = tp.zeros(3)

    returned = tp.from_file(path, shared=False, size=3, dtype=tp.float32, out=destination)

    assert returned is destination
    np.testing.assert_array_equal(_from_numpy(destination), [1.0, 2.0, 3.0])


def test_the_out_variant_rejects_a_mismatched_dtype(tmp_path):
    path = _write(tmp_path / "data.bin", np.array([1.0, 2.0], dtype=np.float32))
    destination = tp.zeros(2, dtype=tp.int64)

    with pytest.raises((RuntimeError, TypeError)):
        tp.from_file(path, shared=False, size=2, dtype=tp.float32, out=destination)
