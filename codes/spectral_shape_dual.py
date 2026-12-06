# Spectral-Shape Dual method (our method)


import numpy as np
from dtw_nn import run_dtw_nn     

def cumulative_spectrum(series):
    magnitude = np.abs(np.fft.rfft(series))
    running_total = np.cumsum(magnitude)
    return running_total / (running_total[-1] + 1e-9)


def standardize(values):
    return (values - values.mean()) / (values.std() + 1e-9)


def run_spectral_shape_dual(reference_series, test_series, warping_window):
    # time branch
    time_distances = run_dtw_nn(reference_series, test_series, warping_window)

    # spectral-shape branch
    reference_curves = np.array([cumulative_spectrum(s) for s in reference_series])
    spectral_distances = []
    for series in test_series:
        test_curve = cumulative_spectrum(series)
        differences = reference_curves - test_curve
        distances = np.sqrt((differences ** 2).sum(axis=1))
        spectral_distances.append(distances.min())
    spectral_distances = np.array(spectral_distances)

    return standardize(time_distances) + standardize(spectral_distances)
