# Dual-DTW Nearest Neighbour method (our first improved method)
#
# A single DTW-NN only looks at the time shape of the signature. This method adds a second view, i.e., it also runs DTW-NN on the frequency spectrum of the signature.
# The two distances are standardized and added, so a signature is flagged as unknown if it differs from the known drones in either its time shape or its frequency content.

import numpy as np
from dtw_nn import run_dtw_nn      # reuse the DTW nearest-neighbour distance


def to_spectrum(series):
    spectrum = np.log1p(np.abs(np.fft.rfft(series)))
    return (spectrum - spectrum.mean()) / (spectrum.std() + 1e-9)


def standardize(values):
    return (values - values.mean()) / (values.std() + 1e-9)


def run_dual_dtw_nn(reference_series, test_series, warping_window):
    # time branch
    time_distances = run_dtw_nn(reference_series, test_series, warping_window)

    # frequency branch
    reference_spectra = [to_spectrum(s) for s in reference_series]
    test_spectra = [to_spectrum(s) for s in test_series]
    frequency_distances = run_dtw_nn(reference_spectra, test_spectra, warping_window)

    # standardize each branch so they share one scale, then add them
    return standardize(time_distances) + standardize(frequency_distances)
