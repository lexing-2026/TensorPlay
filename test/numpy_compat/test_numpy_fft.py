"""The Fourier namespace checked against real numpy.

Complex results are compared with their real and imaginary parts together, so
a sign or scaling error cannot hide inside an absolute value.
"""

import numpy as real_np
import pytest

import tensorplay._numpy as np


def _close(got, want, rtol=1e-9, atol=1e-10):
    got = real_np.asarray(got.tolist() if hasattr(got, "tolist") else got)
    want = real_np.asarray(want.tolist() if hasattr(want, "tolist") else want)
    return real_np.allclose(got, want, rtol=rtol, atol=atol)


def _check(got, want):
    assert _close(got, want), (got, want)


SIGNAL = real_np.array([1.0, 2.0, 4.0, 8.0])


def test_fft_matches_numpy():
    _check(np.fft.fft(np.array(SIGNAL)), real_np.fft.fft(SIGNAL))


def test_fft_of_an_impulse_is_flat():
    impulse = real_np.zeros(5)
    impulse[0] = 1.0
    _check(np.fft.fft(np.array(impulse)), real_np.ones(5, dtype=real_np.complex128))


def test_fft_with_a_requested_length_pads_the_signal():
    _check(
        np.fft.fft(np.array(SIGNAL), n=6),
        real_np.fft.fft(SIGNAL, n=6),
    )


def test_fft_with_a_shorter_requested_length_truncates():
    _check(
        np.fft.fft(np.array(SIGNAL), n=2),
        real_np.fft.fft(SIGNAL, n=2),
    )


def test_ifft_is_the_inverse_of_fft():
    transformed = np.fft.fft(np.array(SIGNAL))
    _check(np.fft.ifft(transformed), SIGNAL)


def test_ifft_matches_numpy():
    _check(np.fft.ifft(np.array(SIGNAL)), real_np.fft.ifft(SIGNAL))


@pytest.mark.parametrize("norm", ["backward", "forward", "ortho"])
def test_fft_normalizations(norm):
    _check(
        np.fft.fft(np.array(SIGNAL), norm=norm),
        real_np.fft.fft(SIGNAL, norm=norm),
    )


def test_fft_rejects_an_unknown_normalization():
    with pytest.raises(RuntimeError, match="normalization"):
        np.fft.fft(np.array(SIGNAL), norm="bogus")


def test_fft_over_an_axis():
    values = real_np.arange(8.0).reshape(2, 4)
    for axis in (0, 1):
        _check(
            np.fft.fft(np.array(values), axis=axis),
            real_np.fft.fft(values, axis=axis),
        )


def test_rfft_matches_numpy():
    _check(np.fft.rfft(np.array(SIGNAL)), real_np.fft.rfft(SIGNAL))


def test_rfft_keeps_the_positive_frequencies_only():
    out = np.fft.rfft(np.array(SIGNAL))
    assert tuple(out.shape) == (real_np.fft.rfft(SIGNAL).shape)


def test_irfft_inverts_rfft():
    half = np.fft.rfft(np.array(SIGNAL))
    _check(np.fft.irfft(half), SIGNAL)


def test_irfft_with_a_requested_length():
    half = real_np.fft.rfft(SIGNAL)
    _check(
        np.fft.irfft(np.array(half), n=6),
        real_np.fft.irfft(half, n=6),
    )


def test_fft2_matches_numpy():
    values = real_np.arange(8.0).reshape(2, 4)
    _check(np.fft.fft2(np.array(values)), real_np.fft.fft2(values))


def test_ifft2_inverts_fft2():
    values = real_np.arange(8.0).reshape(2, 4)
    transformed = np.fft.fft2(np.array(values))
    _check(np.fft.ifft2(transformed), values)


def test_fftn_matches_numpy():
    values = real_np.arange(24.0).reshape(2, 3, 4)
    _check(np.fft.fftn(np.array(values)), real_np.fft.fftn(values))


def test_ifftn_inverts_fftn():
    values = real_np.arange(24.0).reshape(2, 3, 4)
    transformed = np.fft.fftn(np.array(values))
    _check(np.fft.ifftn(transformed), values)


def test_fftn_over_a_subset_of_axes():
    values = real_np.arange(24.0).reshape(2, 3, 4)
    _check(
        np.fft.fftn(np.array(values), axes=(1, 2)),
        real_np.fft.fftn(values, axes=(1, 2)),
    )


def test_rfft2_and_irfft2_round_trip():
    values = real_np.arange(8.0).reshape(2, 4)
    transformed = np.fft.rfft2(np.array(values))
    _check(transformed, real_np.fft.rfft2(values))
    _check(np.fft.irfft2(transformed), values)


def test_rfftn_and_irfftn_round_trip():
    values = real_np.arange(24.0).reshape(2, 3, 4)
    transformed = np.fft.rfftn(np.array(values))
    _check(transformed, real_np.fft.rfftn(values))
    _check(np.fft.irfftn(transformed), values)


def test_hfft_of_a_real_spectrum():
    spectrum = real_np.array([1.0, 2.0, 3.0, 4.0])
    _check(np.fft.hfft(np.array(spectrum)), real_np.fft.hfft(spectrum))


def test_ihfft_is_the_inverse_of_hfft():
    spectrum = real_np.array([1.0, 2.0, 3.0, 4.0])
    reconstructed = np.fft.ihfft(np.fft.hfft(np.array(spectrum)))
    _check(reconstructed, real_np.fft.ihfft(real_np.fft.hfft(spectrum)))


def test_fftshift_rolls_the_zero_frequency_to_the_centre():
    values = real_np.array([0.0, 1.0, 2.0, 3.0])
    _check(np.fft.fftshift(np.array(values)), real_np.fft.fftshift(values))


def test_ifftshift_undoes_fftshift():
    values = real_np.arange(9.0)
    shifted = np.fft.fftshift(np.array(values))
    _check(np.fft.ifftshift(shifted), values)


def test_fftshift_over_an_axis():
    values = real_np.arange(8.0).reshape(2, 4)
    _check(
        np.fft.fftshift(np.array(values), axes=1),
        real_np.fft.fftshift(values, axes=1),
    )


def test_fftfreq_matches_numpy():
    _check(np.fft.fftfreq(5), real_np.fft.fftfreq(5))
    _check(np.fft.fftfreq(5, 0.25), real_np.fft.fftfreq(5, 0.25))


def test_rfftfreq_matches_numpy():
    _check(np.fft.rfftfreq(6), real_np.fft.rfftfreq(6))
    _check(np.fft.rfftfreq(6, 0.5), real_np.fft.rfftfreq(6, 0.5))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
