# Run all 8 methods on the DIAT-uSAT dataset.

# It reads the six official classes, turns each spectrogram image into a 1-D signature (invert the jet colormap, crop the border, sum over Doppler).
# It keeps 150 images per class, resamples to 128 and z-normalizes, then runs the eight detectors under the leave-one-type-out protocol.

# HOW TO RUN
# 1. Put this file in your "Project Codes" folder (with mp_discord.py, merlin.py, preprocessing.py, ...).
# 2. Set DATA_DIR below to the folder that holds the DIAT-uSAT class zips (3_long_blade_rotor.zip, Bird.zip, drone_1.zip, RC plane_1.zip, ...).
# 3. Python run_diat_full_on_pc.py
# Results go to a RESULTS_8methods folder next to DATA_DIR.


import os, sys, io, csv, time, zipfile
import numpy as np
from PIL import Image

# ---- EDIT THESE TWO PATHS ----
PROJECT_CODES = r"."
DATA_DIR      = r"E:\DATASETS\A_Drone_MicroDoppler_like_TSMS\DIAT_uSAT\DIAT-uSAT_dataset\DIAT-uSAT_dataset"
# ------------------------------
MAX_PER_CLASS = 150
SEEDS = [0, 1, 2]


CLASS_ZIPS = {
    "3-long-blade rotor":   ["3_long_blade_rotor.zip"],
    "3-short-blade rotor":  ["3_short_blade_rotor_1.zip", "3_short_blade_rotor_2.zip"],
    "Bird":                 ["Bird.zip"],
    "Bird+mini-helicopter": ["Bird+mini-helicopter_1.zip", "Bird+mini-helicopter_2.zip"],
    "drone":                ["drone_1.zip", "drone_2.zip"],
    "RC plane":             ["RC plane_1.zip", "RC plane_2.zip"],
}

sys.path.insert(0, PROJECT_CODES)
from sklearn.metrics import roc_auc_score, average_precision_score
from joblib import Parallel, delayed
import preprocessing
from mp_discord import run_mp_discord
from merlin import run_merlin
from dtw_nn import run_dtw_nn
from isolation_forest import run_isolation_forest
from one_class_svm import run_one_class_svm
from local_outlier_factor import run_local_outlier_factor
from dual_dtw_nn import run_dual_dtw_nn
from spectral_shape_dual import run_spectral_shape_dual

METHODS = {
    "MP-Discord":          (run_mp_discord,           {"window_length": 32}),
    "MERLIN":              (run_merlin,               {"minimum_length": 25, "maximum_length": 35}),
    "DTW-NN":              (run_dtw_nn,               {"warping_window": 10}),
    "Isolation Forest":    (run_isolation_forest,     {"random_seed": 0}),
    "One-Class SVM":       (run_one_class_svm,        {"nu_value": 0.1, "gamma_value": "scale"}),
    "LOF":                 (run_local_outlier_factor, {"number_of_neighbors": 20}),
    "Dual-DTW-NN":         (run_dual_dtw_nn,          {"warping_window": 10}),
    "Spectral-Shape Dual": (run_spectral_shape_dual,  {"warping_window": 10}),
}

def build_dataset():
    signatures, labels = [], []
    for class_id, (class_name, zip_names) in enumerate(CLASS_ZIPS.items()):
        members = []
        for zip_name in zip_names:
            zip_path = os.path.join(DATA_DIR, zip_name)
            zf = zipfile.ZipFile(zip_path)
            for name in zf.namelist():
                if name.lower().endswith((".jpg", ".jpeg", ".png")):
                    members.append((zip_path, name))
        members.sort()
        members = members[:MAX_PER_CLASS]       
        for zip_path, name in members:
            with zipfile.ZipFile(zip_path) as zf:
                data = zf.read(name)
            signatures.append(preprocessing.diat_signature(io.BytesIO(data)))
            labels.append(class_id)
        print("  loaded %3d images for class %d (%s)" % (len(members), class_id, class_name), flush=True)
    return signatures, np.array(labels)

def split_one_fold(X, y, unknown_type, seed):
    rng = np.random.default_rng(seed)
    is_unknown = (y == unknown_type)
    known = X[~is_unknown]
    order = rng.permutation(len(known))
    cut = 2 * len(known) // 3
    reference = list(known[order[:cut]])
    test = list(np.vstack([known[order[cut:]], X[is_unknown]]))
    labels = np.r_[np.zeros(len(order) - cut), np.ones(int(is_unknown.sum()))].astype(int)
    return reference, test, labels

def evaluate_method(fn, params, X, y):
    folds = [(seed, ut) for seed in SEEDS for ut in sorted(set(y.tolist()))]
    def one_fold(unknown_type, seed):
        reference, test, labels = split_one_fold(X, y, unknown_type, seed)
        start = time.perf_counter()
        scores = fn(reference, test, **params)
        elapsed = time.perf_counter() - start
        return roc_auc_score(labels, scores), average_precision_score(labels, scores), elapsed
    out = Parallel(n_jobs=-1)(delayed(one_fold)(ut, seed) for (seed, ut) in folds)
    return (float(np.mean([o[0] for o in out])),
            float(np.mean([o[1] for o in out])),
            float(np.sum([o[2] for o in out])))

def main():
    out_dir = os.path.join(os.path.dirname(DATA_DIR.rstrip("\\/")), "RESULTS_8methods")
    os.makedirs(out_dir, exist_ok=True)
    print("building DIAT signatures from the image zips ...")
    signatures, y = build_dataset()
    X, _ = preprocessing.make_dataset(signatures, y) 
    print("dataset:", X.shape, "classes", sorted(set(y.tolist())))
    results = {}
    for name, (fn, params) in METHODS.items():
        auc, auprc, elapsed = evaluate_method(fn, params, X, y)
        results[name] = (auc, auprc, elapsed)
        print("  %-20s AUC=%.3f  AUPRC=%.3f  Time=%.1fs" % (name, auc, auprc, elapsed), flush=True)
    with open(os.path.join(out_dir, "DIAT_results.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["Method", "AUC", "AUPRC", "Time_s"])
        for name in METHODS:
            w.writerow([name, "%.4f" % results[name][0], "%.4f" % results[name][1], "%.2f" % results[name][2]])
    print("saved results to", out_dir)

if __name__ == "__main__":
    main()
