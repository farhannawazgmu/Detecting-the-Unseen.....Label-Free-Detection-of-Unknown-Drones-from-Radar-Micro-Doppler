# Local Outlier Factor method
# Each signature is treated as a single point (its 128 values are the features).

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import LocalOutlierFactor


def run_local_outlier_factor(reference_series, test_series, number_of_neighbors):
    reference_series = np.array(reference_series)
    test_series = np.array(test_series)

    scaler = StandardScaler()
    reference_scaled = scaler.fit_transform(reference_series)
    test_scaled = scaler.transform(test_series)

    model = LocalOutlierFactor(n_neighbors=number_of_neighbors, novelty=True)
    model.fit(reference_scaled)

    anomaly_scores = -model.decision_function(test_scaled)
    return anomaly_scores
