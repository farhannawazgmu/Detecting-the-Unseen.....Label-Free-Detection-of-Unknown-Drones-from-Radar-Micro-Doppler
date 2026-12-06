# Preprocessing: Turn the raw recordings of each dataset into clean 1-D signatures.

# For every dataset we:
#   1. load the raw recordings,
#   2. build a 1-D micro-Doppler signature from each one,
#   3. resample every signature to the same length (L = 128) and z-normalize it.

# The raw data is different for each dataset, so step 2 is done a little differently for each one.

import os
import glob
import numpy as np
from scipy.signal import stft, decimate
from scipy.io import loadmat
from PIL import Image
import matplotlib

L = 128


# ----------------------------------------------------------------------
# Step 2: Build a 1-D signature from one raw recording (per dataset)
# ----------------------------------------------------------------------

def simulated_signature(raw_signal):
    frequencies, times, spectrogram = stft(raw_signal, fs=50000, nperseg=128, noverlap=96, return_onesided=False)
    energy_over_time = (np.abs(spectrogram) ** 2).sum(axis=0)
    return decimate(energy_over_time, 3, zero_phase=True)


def tsms_signature(raw_signal):
    frequencies, times, spectrogram = stft(raw_signal, fs=65536, nperseg=256, noverlap=224, return_onesided=False)
    power = np.abs(np.fft.fftshift(spectrogram, axes=0)) ** 2
    power = np.clip(power - np.median(power, axis=1, keepdims=True), 0, None)
    energy_over_time = np.log1p(power.sum(axis=0))
    return energy_over_time[3:-3]        # the first/last STFT frames are artifacts


def raddar_signature(range_doppler_map):
    return range_doppler_map.mean(axis=0)


def astra_signature(feature_row):
    return np.asarray(feature_row, dtype=float)


_jet_lookup = np.array([matplotlib.colormaps["jet"](i / 255.0)[:3] for i in range(256)]) * 255.0


def diat_signature(image, resize_w=300, resize_h=80):

    im = image if isinstance(image, Image.Image) else Image.open(image)
    im = im.convert("RGB")
    arr = np.asarray(im, dtype=float)
    nonwhite = ~((arr[:, :, 0] > 245) & (arr[:, :, 1] > 245) & (arr[:, :, 2] > 245))
    rows = np.where(nonwhite.any(axis=1))[0]
    cols = np.where(nonwhite.any(axis=0))[0]
    if len(rows) and len(cols):
        im = im.crop((cols.min(), rows.min(), cols.max() + 1, rows.max() + 1))
    im = im.resize((resize_w, resize_h))
    pixels = np.asarray(im, dtype=float).reshape(-1, 3)
    nearest = ((pixels[:, None, :] - _jet_lookup[None, :, :]) ** 2).sum(axis=2).argmin(axis=1) / 255.0
    energy = nearest.reshape(resize_h, resize_w)
    return energy.sum(axis=0)        


def sixtyghz_signature(slow_time_window):
   
    window = np.asarray(slow_time_window)
    return np.abs(window - window.mean())


# ----------------------------------------------------------------------
# Load Each Dataset - A list of raw 1-D signatures + their class labels
# ----------------------------------------------------------------------

def load_simulated(simulated_folder, max_per_class=None):
    drone_types = ["quad", "hexa", "quad3", "bigquad"]
    signatures, labels = [], []
    for class_id, drone_type in enumerate(drone_types):
        files = sorted(glob.glob(os.path.join(simulated_folder, drone_type, "*.npy")))
        if max_per_class is not None:
            files = files[:max_per_class]
        for file_path in files:
            raw_signal = np.load(file_path)
            signatures.append(simulated_signature(raw_signal))
            labels.append(class_id)
    return signatures, np.array(labels)


def load_tsms(tsms_folder, distance="10m", max_per_class=None):
    drones = ["Inspire 2", "Matrice 30", "Mavic 2 Pro", "Phantom 4 Pro"]
    signatures, labels = [], []
    for class_id, drone in enumerate(drones):
        files = sorted(glob.glob(os.path.join(tsms_folder, distance, drone, "*.mat")))
        if max_per_class is not None:
            files = files[:max_per_class]
        for file_path in files:
            raw_signal = loadmat(file_path)["data"].ravel().astype(complex)
            signatures.append(tsms_signature(raw_signal))
            labels.append(class_id)
    return signatures, np.array(labels)


def load_raddar(raddar_folder, max_per_class=None):
    classes = ["Drones", "Cars", "People"]
    signatures, labels = [], []
    for class_id, class_name in enumerate(classes):
        files = sorted(glob.glob(os.path.join(raddar_folder, class_name, "*", "*.csv")))
        if max_per_class is not None:
            files = files[:max_per_class]
        for file_path in files:
            range_doppler_map = np.loadtxt(file_path, delimiter=",")
            signatures.append(raddar_signature(range_doppler_map))
            labels.append(class_id)
    return signatures, np.array(labels)


# ----------------------------------------------------------------------
# Step 3: Resample to a Common length + z-normalize
# ----------------------------------------------------------------------

def resample_and_normalize(signature, length=L):
    old_positions = np.linspace(0, 1, len(signature))
    new_positions = np.linspace(0, 1, length)
    stretched = np.interp(new_positions, old_positions, np.asarray(signature, float))
    return (stretched - stretched.mean()) / (stretched.std() + 1e-9)


def make_dataset(signatures, labels, length=L):
    X = np.array([resample_and_normalize(s, length) for s in signatures])
    return X, labels
