# One-Class SVM method
# Each signature is treated as a single point (its 128 values are the features).

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


def run_one_class_svm(reference_series, test_series, nu_value, gamma_value):
    reference_series = np.array(reference_series)
    test_series = np.array(test_series)

    scaler = StandardScaler()
    reference_scaled = scaler.fit_transform(reference_series)
    test_scaled = scaler.transform(test_series)

    model = OneClassSVM(nu=nu_value, gamma=gamma_value)
    model.fit(reference_scaled)

    anomaly_scores = -model.decision_function(test_scaled)
    return anomaly_scores
