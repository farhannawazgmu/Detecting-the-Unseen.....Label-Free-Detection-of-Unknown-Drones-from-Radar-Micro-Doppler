# DTW Nearest Neighbour method
# For each test signature we compute the DTW distance to every known drone and keep the smallest one (the nearest neighbour). 
# A large nearest distance means the signature is unlike all known drones, so it is probably an unknown one.

# This is the fast (vectorized) version.

import numpy as np


def dtw_distance_to_each_reference(test_series, reference_matrix, warping_window):
    number_of_references = reference_matrix.shape[0]
    n = len(test_series)
    m = reference_matrix.shape[1]

    cost = np.full((number_of_references, n + 1, m + 1), np.inf)
    cost[:, 0, 0] = 0.0

    for i in range(1, n + 1):
        j_low = max(1, i - warping_window + 1)
        j_high = min(m, i + warping_window - 1)
        for j in range(j_low, j_high + 1):
            local_cost = (test_series[i - 1] - reference_matrix[:, j - 1]) ** 2
            best_previous = np.minimum(np.minimum(cost[:, i - 1, j],      # came from below
                                                  cost[:, i, j - 1]),     # came from left
                                       cost[:, i - 1, j - 1])             # came from diagonal
            cost[:, i, j] = local_cost + best_previous

    return np.sqrt(cost[:, n, m])


def run_dtw_nn(reference_series, test_series, warping_window):
    reference_matrix = np.asarray(reference_series, dtype=float)

    anomaly_scores = []
    for test in test_series:
        distances = dtw_distance_to_each_reference(np.asarray(test, dtype=float),
                                                   reference_matrix, warping_window)
        anomaly_scores.append(distances.min())    # the nearest reference
    return np.array(anomaly_scores)
