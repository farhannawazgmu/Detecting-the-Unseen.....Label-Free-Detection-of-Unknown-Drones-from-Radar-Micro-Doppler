# Generate the simulated drone dataset (the Chen micro-Doppler model).

# This file ONLY generates the raw radar return (a complex time-domain signal) for each recording, the same kind of raw data the real TSMS dataset gives us.

# A drone return is built from spinning rotor blades. Each point on a blade keeps moving towards and away from the radar, which modulates the phase of the reflected signal -> the micro-Doppler effect.
# Run this file:   python generate_simulated_dataset.py
# It creates one folder per drone type with the raw recordings saved as .npy files.

import os
import numpy as np

# ---- radar settings ----
SPEED_OF_LIGHT = 3e8
CARRIER_FREQUENCY = 3.75e9          # Hz
SAMPLING_RATE = 50000               # Hz
RECORDING_SECONDS = 0.2
WAVELENGTH = SPEED_OF_LIGHT / CARRIER_FREQUENCY
TIME = np.arange(0, RECORDING_SECONDS, 1.0 / SAMPLING_RATE)

RECORDINGS_PER_TYPE = 150
SIGNAL_TO_NOISE_DB = 15

# The four drone types = four sets of rotor parameters 
DRONE_TYPES = {
    "quad":    {"rotors": 4, "blades": 2, "rpm": 6000, "blade_length": 0.12, "body_speed": 0.5},
    "hexa":    {"rotors": 6, "blades": 2, "rpm": 5000, "blade_length": 0.13, "body_speed": 0.8},
    "quad3":   {"rotors": 4, "blades": 3, "rpm": 5500, "blade_length": 0.11, "body_speed": 0.3},
    "bigquad": {"rotors": 4, "blades": 2, "rpm": 3500, "blade_length": 0.17, "body_speed": 0.6},
}


def one_rotor(time_axis, blades, rpm, blade_length, start_phase, points_along_blade=18):
    angular_speed = 2 * np.pi * rpm / 60
    signal = np.zeros(len(time_axis), dtype=complex)
    radii = np.linspace(0.05 * blade_length, blade_length, points_along_blade)
    weights = radii / radii.sum()
    for blade in range(blades):
        blade_phase = start_phase + 2 * np.pi * blade / blades
        for radius, weight in zip(radii, weights):
            signal += weight * np.exp(1j * 4 * np.pi / WAVELENGTH * radius * np.sin(angular_speed * time_axis + blade_phase))
    return signal / blades


def one_drone(time_axis, parameters, seed):
    random_generator = np.random.default_rng(seed)
    signal = np.zeros(len(time_axis), dtype=complex)
    start_phases = random_generator.uniform(0, 2 * np.pi, parameters["rotors"])
    rotor_rpms = parameters["rpm"] * (1 + 0.02 * random_generator.standard_normal(parameters["rotors"]))
    for rpm, phase in zip(rotor_rpms, start_phases):
        signal += one_rotor(time_axis, parameters["blades"], rpm, parameters["blade_length"], phase)
    signal = signal / parameters["rotors"]
    signal = signal * np.exp(1j * 2 * np.pi * (2 * parameters["body_speed"] / WAVELENGTH) * time_axis)
    return signal


def make_raw_recording(parameters, seed):
    noise_power = 10 ** (-SIGNAL_TO_NOISE_DB / 10)
    random_generator = np.random.default_rng(seed)
    noise = np.sqrt(noise_power / 2) * (random_generator.standard_normal(len(TIME)) + 1j * random_generator.standard_normal(len(TIME)))
    raw_signal = one_drone(TIME, parameters, seed) + noise
    shift_generator = np.random.default_rng(seed + 3)
    raw_signal = np.roll(raw_signal, shift_generator.integers(0, len(raw_signal)))
    return raw_signal


def main():
    output_folder = os.path.dirname(os.path.abspath(__file__))
    for class_id, (type_name, parameters) in enumerate(DRONE_TYPES.items()):
        type_folder = os.path.join(output_folder, type_name)
        os.makedirs(type_folder, exist_ok=True)
        for recording_number in range(RECORDINGS_PER_TYPE):
            # 1000 * class_id keeps the seed ranges of the four types from overlapping
            seed = 1000 * class_id + recording_number
            raw_signal = make_raw_recording(parameters, seed)
            file_name = "%s_%03d.npy" % (type_name, recording_number + 1)
            np.save(os.path.join(type_folder, file_name), raw_signal)
        print("saved %d raw recordings for %s" % (RECORDINGS_PER_TYPE, type_name))
    print("done")


if __name__ == "__main__":
    main()
