# Isolation Forest method
# Here we treat each signature as a single point (its 128 values are the features).

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest


def run_isolation_forest(reference_series, test_series, random_seed):
    reference_series = np.array(reference_series)
    test_series = np.array(test_series)

    # scale the features
    scaler = StandardScaler()
    reference_scaled = scaler.fit_transform(reference_series)
    test_scaled = scaler.transform(test_series)

    model = IsolationForest(random_state=random_seed)
    model.fit(reference_scaled)

    anomaly_scores = -model.decision_function(test_scaled)
    return anomaly_scores
