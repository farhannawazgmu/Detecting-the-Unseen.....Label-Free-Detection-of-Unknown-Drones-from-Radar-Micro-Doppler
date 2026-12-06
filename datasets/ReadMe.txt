# Datasets

Six datasets are used in the paper, two synthetic and four real. The raw files are large,
so they are not stored here. Each folder has an "INFO.txt" with the official download link
and the exact layout the code expects. 


Before rebuilding it from raw data, one need to download each dataset into its folder.

The Simulated dataset needs no download. It is built from the Chen model by
"../codes/generate_simulated_dataset.py" (or live inside the notebook).

## The balanced subset
Several of the datasets are larger than we need. To keep them comparable in size we use a
balanced subset of each, with the number of recordings per class given in Table 3 of the
paper. We fix this subset with a deterministic rule, i.e., we keep the first recordings of each
class after sorting the files by name, so the choice can be reproduced. The counts per class
are Simulated 30, ASTRA 150, TSMS 50, RAD-DAR 180, DIAT 150, and 60 GHz about three windows
per dynamic capture.

## Signatures
- Energy-over-time: Simulated, ASTRA, TSMS, DIAT, 60 GHz.
- Velocity profile: RAD-DAR.
Every signature is resampled to length 128 and z-normalized. Table 4 of the paper has the
full chain for each dataset.