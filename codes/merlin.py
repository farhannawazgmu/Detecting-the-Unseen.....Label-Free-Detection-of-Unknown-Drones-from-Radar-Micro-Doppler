# MERLIN method (the original algorithm from the paper)

# This is the fast (vectorized) version. 
# Building the windows and finding each window's nearest-neighbour distance are done with numpy in one shot instead of a Python loop per window. 
# The DRAG logic and the r-schedule are unchanged, so the discord distances are exactly the same as the plain version.

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def build_windows(series, window_length):
    windows = sliding_window_view(np.asarray(series, dtype=float), window_length)
    means = windows.mean(axis=1, keepdims=True)
    standard_deviations = windows.std(axis=1, keepdims=True)
    return (windows - means) / (standard_deviations + 1e-9)


def nearest_distance_for_each_window(test_windows, library_windows):
    test_squared = (test_windows ** 2).sum(axis=1)
    library_squared = (library_windows ** 2).sum(axis=1)
    cross_term = test_windows @ library_windows.T
    distance_squared = test_squared[:, None] + library_squared[None, :] - 2.0 * cross_term
    distance_squared = np.maximum(distance_squared, 0.0)
    return np.sqrt(distance_squared.min(axis=1))


def drag_discord(test_windows, library_windows, r):
    
    nearest = nearest_distance_for_each_window(test_windows, library_windows)

    # Phase 1: candidate selection
    survivors = nearest[nearest >= r]

    if survivors.size == 0:
        return None   # r was too large -> failure

    # Phase 2: refinement
    return float(survivors.max())


def merlin_discords_for_one_signature(test_signature, library_windows_by_length,
                                      minimum_length, maximum_length):

    discord_by_length = {}
    previous_distances = []

    for window_length in range(minimum_length, maximum_length + 1):
        test_windows = build_windows(test_signature, window_length)
        library_windows = library_windows_by_length[window_length]

        if window_length == minimum_length:
            # Step 1: First length            
            r = 2.0 * np.sqrt(window_length)
            result = drag_discord(test_windows, library_windows, r)
            while result is None:
                r = r / 2.0
                result = drag_discord(test_windows, library_windows, r)

        elif window_length < minimum_length + 5:
            # Step 2: Next four lengths
            r = 0.99 * previous_distances[-1]
            result = drag_discord(test_windows, library_windows, r)
            while result is None:
                r = 0.99 * r
                result = drag_discord(test_windows, library_windows, r)

        else:
            # Step 3: All remaining lengths
            last_five = previous_distances[-5:]
            mean_distance = np.mean(last_five)
            std_distance = np.std(last_five)
            r = mean_distance - 2.0 * std_distance
            result = drag_discord(test_windows, library_windows, r)
            while result is None:
                r = r - std_distance
                result = drag_discord(test_windows, library_windows, r)

        discord_by_length[window_length] = result
        previous_distances.append(result)

    return discord_by_length


def run_merlin(reference_series, test_series, minimum_length, maximum_length):
    library = np.concatenate([np.asarray(s, dtype=float) for s in reference_series])
    library_windows_by_length = {}
    for window_length in range(minimum_length, maximum_length + 1):
        library_windows_by_length[window_length] = build_windows(library, window_length)

    discords_per_signature = []
    for signature in test_series:
        discords_per_signature.append(
            merlin_discords_for_one_signature(signature, library_windows_by_length,
                                              minimum_length, maximum_length))


    standardized_scores = []
    for window_length in range(minimum_length, maximum_length + 1):
        scores = np.array([d[window_length] for d in discords_per_signature])
        standardized = (scores - scores.mean()) / (scores.std() + 1e-9)
        standardized_scores.append(standardized)

    final_scores = np.array(standardized_scores).max(axis=0)
    return final_scores
