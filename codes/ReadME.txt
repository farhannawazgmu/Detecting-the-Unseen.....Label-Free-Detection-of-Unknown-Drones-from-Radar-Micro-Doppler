# Codes

Every file is plain Python and uses only numpy, scipy and scikit-learn.
There is no matrix-profile or DTW library, both are written out in full here.

## The main file
- "main.ipynb" runs the whole experiment step by step. For every dataset it shows
  the raw recording, the preprocessing stages and the final signature, then it runs
  the eight detectors with the leave-one-type-out protocol and plots the results.
  Set the three dataset paths in the block at the top ("ASTRA_CSV", "TSMS_DIR" and
  "RADDAR_DIR") to where the data is on your machine, then run every cell from top to
  bottom. Simulated, ASTRA, TSMS and RAD-DAR run live. DIAT and 60 GHz take hours to
  run (the MERLIN sweep over the DIAT images alone takes about some hours), so they are
  produced once by the two scripts below and read from "stored_results/".

## The pipeline
- "preprocessing.py" builds the 1-D signature for each dataset, then resamples
  to length 128 and z-normalizes.
- "generate_simulated_dataset.py" builds the simulated dataset from the Chen
  micro-Doppler model.

## The eight detectors (one file each)
- "mp_discord.py", "merlin.py", "dtw_nn.py" (time-series baselines)
- "isolation_forest.py", "one_class_svm.py", "local_outlier_factor.py" (point baselines)
- "dual_dtw_nn.py", "spectral_shape_dual.py" (our two fused detectors)

## The two slow runs (run on a PC, not inside the notebook)
- "run_diat_on_pc.py" builds DIAT-uSAT from the official image zips and runs all
  eight detectors.
- "run_60ghz_on_pc.py" builds the 60 GHz dataset from the radar cubes and runs
  all eight detectors.
  Both write a results CSV; the copies in "stored_results/" are what the notebook reads.

## Folders
- "stored_results/" the saved DIAT and 60 GHz results that the notebook reads.
- "samples/" a few small example files, only used for the DIAT and 60 GHz
  step-by-step plots so they draw without the full datasets.

## How to set it up
pip install -r requirements.txt
jupyter notebook main.ipynb
