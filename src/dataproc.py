### Imports ###
import numpy as np
import pandas as pd
import xarray as xr
import re

### Directories ###
rawdir = "../data/raw/"
procdir = "../data/processed/"

### Get Raw Data ###
## Load Data Files
ds_ncei = pd.read_csv(
    rawdir
    + "0278827/1.1/data/0-data/dataset-766334_nitrogen-and-carbon-fixation-rates-bulk-seawater__v1.tsv",
    sep="\t",
)
# SST Dataset WIP

## Concatenate SST per station location
ds_full = ds_ncei  # WIP

### Variable encoding ###
df = ds_full[["Station", "Latitude", "Longitude"]]
df["N2_fix"] = pd.to_numeric(ds_full["N2_fix"], errors="coerce")
df["C_fix"] = pd.to_numeric(ds_full["C_fix"], errors="coerce")

### Sample treatment features ###
treatmentFeatures = ["temp", "Fe", "P"]


def expandSample(row):
    reg = [r"Hi", r"P|Rep", r"Fe|Rep"]
    val = [bool(re.search(rstr, row["Sample_D"])) for rstr in reg]
    # Return (Temperature, Fe Added, P Added)
    return pd.Series(
        [0 + (3 if val[0] else 0), (2 if val[1] else 0), (50 if val[2] else 0)],
        index=treatmentFeatures,
    )


df[treatmentFeatures] = ds_full.apply(expandSample, axis=1)

### Save Processed Dataset ###
df.to_csv(procdir + "data.csv")
