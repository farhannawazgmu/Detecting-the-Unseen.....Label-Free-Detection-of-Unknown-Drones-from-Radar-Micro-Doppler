# MP-Discord method
# This is the fast (vectorized) version. It uses numpy to do all the window comparisons at once instead of one Python loop per window.

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def z_normalize_rows(windows):
    means = windows.mean(axis=1, keepdims=True)
    standard_deviations = windows.std(axis=1, keepdims=True)
    return (windows - means) / (standard_deviations + 1e-9)


def make_all_windows(list_of_series, window_length):
    library = np.concatenate([np.asarray(s, dtype=float) for s in list_of_series])
    windows = sliding_window_view(library, window_length)
    return z_normalize_rows(windows)


def nearest_distances(query_windows, library_windows):
    query_squared = (query_windows ** 2).sum(axis=1)        
    library_squared = (library_windows ** 2).sum(axis=1)    
    cross_term = query_windows @ library_windows.T         
    distance_squared = query_squared[:, None] + library_squared[None, :] - 2.0 * cross_term
    distance_squared = np.maximum(distance_squared, 0.0)    
    return np.sqrt(distance_squared.min(axis=1))           


def run_mp_discord(reference_series, test_series, window_length):

    reference_windows = make_all_windows(reference_series, window_length)

    anomaly_scores = []
    for series in test_series:
        series_windows = z_normalize_rows(sliding_window_view(np.asarray(series, dtype=float),
                                                              window_length))
        nearest = nearest_distances(series_windows, reference_windows)
        anomaly_scores.append(nearest.max())

    return np.array(anomaly_scores)
