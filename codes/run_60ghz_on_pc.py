# 60 GHz UAS & Birds - Energy over time signature.


# HOW TO RUN
# 1. Put this in your "Project Codes" folder (with mp_discord.py, merlin.py, ...).
# 2. Set DATA_DIR to the .pkl folder (...\\MMW_60GHz_UAS_Birds\\Data\\Data).
# 3. Python run_60ghz_TIME_on_pc.py
# Results go to a RESULTS_8methods_TIME folder next to the data.


import os, glob, sys, time, pickle
import numpy as np

# ---- EDIT THESE TWO PATHS ----
PROJECT_CODES = r"."
DATA_DIR      = r"E:\DATASETS\A_Drone_MicroDoppler_like_TSMS\MMW_60GHz_UAS_Birds\Data\Data"
# ------------------------------

WIN, HOP = 500, 250               
N_JOBS = -1
SEEDS  = [0, 1, 2]
CLASSES = {"bird": 0, "mavik": 1, "p3p": 2}        
DYNAMIC = ("rotation", "hover", "50pct", "100pct", "5pct")   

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

def class_of(fname):
    b = os.path.basename(fname).lower()
    if b.startswith("._"):
        return None
    if "still" in b:                 
        return None
    if not any(k in b for k in DYNAMIC):
        return None
    for key, cid in CLASSES.items():
        if b.startswith(key):
            return cid
    return None

def envelopes_from_capture(path):
    d = pickle.load(open(path, "rb")).astype(np.complex64)   
    spatial = np.abs(d).mean(axis=0)
    r, c = np.unravel_index(spatial.argmax(), spatial.shape) 
    s = d[:, r, c]                                           
    out = []
    for st in range(0, len(s) - WIN + 1, HOP):
        w = s[st:st + WIN]
        env = preprocessing.sixtyghz_signature(w)            
        out.append(env)                                    
    return out

def build():
    files = [f for f in sorted(glob.glob(os.path.join(DATA_DIR, "*.pkl"))) if class_of(f) is not None]
    sigs, labels, capture = [], [], []
    for cap_id, f in enumerate(files):
        cid = class_of(f)
        for e in envelopes_from_capture(f):
            sigs.append(e); labels.append(cid); capture.append(cap_id)
    return sigs, np.array(labels), np.array(capture)

def split_by_capture(X, y, cap, unknown, seed):
    rng = np.random.default_rng(seed)
    is_unknown = (y == unknown)
    known_caps = np.unique(cap[~is_unknown])
    order = rng.permutation(known_caps); cut = 2 * len(order) // 3
    ref_caps, test_caps = set(order[:cut].tolist()), set(order[cut:].tolist())
    ref_mask = np.array([(not u) and (k in ref_caps)  for u, k in zip(is_unknown, cap)])
    kt_mask  = np.array([(not u) and (k in test_caps) for u, k in zip(is_unknown, cap)])
    reference = list(X[ref_mask])
    test = list(np.vstack([X[kt_mask], X[is_unknown]]))
    tlabels = np.r_[np.zeros(kt_mask.sum()), np.ones(is_unknown.sum())].astype(int)
    return reference, test, tlabels

def eval_method(fn, pr, X, y, cap):
    folds = [(s, ut) for s in SEEDS for ut in sorted(set(y.tolist()))]
    def one(ut, seed):
        r, t, tl = split_by_capture(X, y, cap, ut, seed)
        a = time.perf_counter(); sc = fn(r, t, **pr); el = time.perf_counter() - a
        return roc_auc_score(tl, sc), average_precision_score(tl, sc), el
    out = Parallel(n_jobs=N_JOBS)(delayed(one)(ut, s) for (s, ut) in folds)
    return (float(np.mean([o[0] for o in out])), float(np.mean([o[1] for o in out])), float(np.sum([o[2] for o in out])))

def main():
    import csv, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    out_dir = os.path.join(os.path.dirname(DATA_DIR.rstrip("\\/")), "RESULTS_8methods_TIME")
    os.makedirs(out_dir, exist_ok=True)
    sigs, y, cap = build()
    names = {v: k for k, v in CLASSES.items()}
    print("built", len(sigs), "windows from", len(np.unique(cap)),
          "dynamic captures; per class",
          {names[c]: int((y == c).sum()) for c in sorted(set(y.tolist()))})
    X, _ = preprocessing.make_dataset(sigs, y)   
    results = {}
    for name, (fn, pr) in METHODS.items():
        a, p, t = eval_method(fn, pr, X, y, cap); results[name] = (a, p, t)
        print(f"  {name:20s} AUC={a:.3f} AUPRC={p:.3f} Time={t:.1f}s", flush=True)
    with open(os.path.join(out_dir, "MMW60GHz_TIME_results.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["Method", "AUC", "AUPRC", "Time_s"])
        for n in METHODS: w.writerow([n, f"{results[n][0]:.4f}", f"{results[n][1]:.4f}", f"{results[n][2]:.2f}"])
    for mi, metric in enumerate(["AUC", "AUPRC"]):
        ns = list(METHODS); vals = [results[n][mi] for n in ns]
        colors = ["#9E1B32" if n == "Spectral-Shape Dual" else ("#2E6CA4" if n in ["Dual-DTW-NN", "Spectral-Shape Dual"] else "#9AA0A6") for n in ns]
        plt.figure(figsize=(11, 5.6)); plt.bar(ns, vals, color=colors, edgecolor="white")
        if metric == "AUC": plt.axhline(0.5, ls="--", lw=1, color="#777")
        for i, v in enumerate(vals): plt.text(i, v + 0.006, f"{v:.3f}", ha="center", fontsize=8)
        plt.ylabel(metric); plt.title("MMW 60GHz UAS & Birds (energy-over-time) — " + metric, fontweight="bold")
        plt.xticks(rotation=18, ha="right"); plt.grid(axis="y", alpha=.25); plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"MMW60GHz_TIME_{metric}.png"), dpi=150, bbox_inches="tight"); plt.close()
    print("saved results to", out_dir)

if __name__ == "__main__":
    main()
