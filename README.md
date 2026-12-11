# Summary

This project attempts to spot and visualize differences in cyanobacteria nitrogen/carbon fixing abilities over location. The final results are prediction models trained on experiments on location tagged sea water samples and then geostatistical analysis run on the residuals of model prediction.

# Project Setup

In the `src` directory are the following Python code files:

- `dataproc.py`: Intakes data from `data/raw/` and saves the processed data as `data/processed/data.csv`
- `regression.py`: Intakes `data/processed/data.csv` and several command-line arguments to train prediction models for a given target column. Trained model objects are directly saved in `models/`
- `spatial.py`: Intakes `data/processed/data.csv` and command-line arguments specifying the model file in `models/` and target variable to analyze. Plotted results are saved in `results/`

- `gsmodels`: Custom geostatistical calculation. Built for broader use cases than in this project
- `plots.py`: Custom graphing support for geostats results. Used by `gsmodels.py` and `spatial.py`

There is also a bash script, `src/genResults.sh`, for complete results running. This generates `results/output.txt` as well for log of results only printed to the console.

# Data Download

The unzipped form of the NCEI dataset used should be in `data/raw/` and comes in a bunch of nested folders with citation and description files. This dataset was downloaded from [this page](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.nodc:0278827) using the option that results in a `.tsv` file. The current version in this repository was downloaded on October 27th, 2026. The NCEI website began undergoing a cloud data overhaul, so this page is not currently responding to retrace more specific directions.

The license for the data provided in `data/raw` is [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/legalcode.en#s3a). Use of this unaltered dataset should be cited like so:
```
Hutchins, D., and Webb, E. Nitrogen and carbon fixation rates from bulk water samples from rv/atlantic cruise at39-05, feb-mar 2018. NOAA National Centers for Environmental Information (2020), 376. Accessed 10/27/26.
```

# Procedure for Results

Make a Python `venv` or other package management environment with Python 3.14.4 and activate it. Ensure the installed pip version is 26.0.1. Use the command `pip install -r requirements.txt` to install the necessary packages.

Enter the source code directory, `src/`, run the `genResults.sh` bash script, and wait for it to finish. A text file containing console output named `output.txt` and relevant figures will generated in `results/` while fitted model files will be in `models/`

# Instructions for unused SST Dataset in EDA notebook

2. For the ocean sea surface temperatures, the NASA datasets used are public access, but they do require making an account registered to NASA's EARTHDATA archive system. The final bulk downloads can be done either through a custom "Earthdata Download" application or by a bash script the website generates and allows you to copy. Since the bash scripts were entirely curls and wgets to nasa.gov links, the scripts were copied to the `data/raw` directory to be run there instead of installing the application. The only modification made to the scripts was removing line 18 and changing line 17 to remove pre-written instances of the logged-in account's username. This also means running the bash scripts in `data\raw` if they are available will directly download the following batches.

- Long-wavelength daytime sea surface temperatures can be downloaded from the "Download All" button at the bottom of [this page](https://search.earthdata.nasa.gov/search/granules?p=C1615934268-OB_DAAC&pg\[0\]\[v\]=f&pg\[0\]\[qt\]=2018-02-11T00%3A00%3A00.000Z%2C2018-03-14T23%3A59%3A59.999Z&pg\[0\]\[oo\]=true&pg\[0\]\[id\]=*.DAY.SST.nc&pg\[0\]\[gsk\]=-start_date&sb\[0\]=-55.81%2C-8.00%2C-22.00%2C13.68&lat=2.84&long=-38.33447368421053&zoom=4.945343947968838). In case the filter options in the link fail, enter the time range 2/11/2018 to 3/14/2018, the spatial range (-8.00 S, -55.81 W) to (13.68 N, --22.00 E), and the granule ID string `*.DAY.SST.nc`. This download should be 32 netCDF files.

- Similarly, long-wavelength nighttime sea surface temperatures come from [this page](https://search.earthdata.nasa.gov/search/granules?p=C1615934256-OB_DAAC&pg\[0\]\[v\]=f&pg\[0\]\[qt\]=2018-02-11T00%3A00%3A00.000Z%2C2018-03-14T23%3A59%3A59.999Z&pg\[0\]\[id\]=*.DAY.NSST.nc&pg\[0\]\[gsk\]=-start_date&sb\[0\]=-55.81%2C-8.00%2C-22.00%2C13.68&lat=2.84&long=-38.33447368421053&zoom=4.945343947968838) with the granule ID string `*.DAY.NSST.nc` instead. This download should be 31 netCDF files (2/16/2018 is missing in this set).
