# Summary

BLANK

# Project Setup

BLANK

# Data Download

1. The unzipped form of the NCEI dataset used should be in `data/raw/` and comes in a bunch of nested folders with citation and description files. This dataset was downloaded from [this page](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.nodc:0278827) with the current version in this repository downloaded on October 27th, 2026.

The NCEI website is going through cloud data upgrades at the moment, so an alternative location is [this page](https://www.bco-dmo.org/dataset/766334]), which is also officially linked from the dataset's documentation. In this case you need to select to download as a "tsv" file and it will only give you the tsv file and not the supporting description files that the NCEI download comes with.

# Procedure for Results

PACKAGE MANAGEMENT DETAILS

Enter the source code directory, `src/`, run the `genResults.sh` bash script, and wait for it to finish. A text file containing console output named `output.txt` and relevant figures will generated in `results/` while fitted model files will be in `models/`

# Appendix A: Instructions for Scrapped SST Dataset

2. For the ocean sea surface temperatures, the NASA datasets used are public access, but they do require making an account registered to NASA's EARTHDATA archive system. The final bulk downloads can be done either through a custom "Earthdata Download" application or by a bash script the website generates and allows you to copy. Since the bash scripts were entirely curls and wgets to nasa.gov links, the scripts were copied to the `data/raw` directory to be run there instead of installing the application. The only modification made to the scripts was removing line 18 and changing line 17 to remove pre-written instances of the logged-in account's username. This also means running the bash scripts in `data\raw` if they are available will directly download the following batches.

- Long-wavelength daytime sea surface temperatures can be downloaded from the "Download All" button at the bottom of [this page](https://search.earthdata.nasa.gov/search/granules?p=C1615934268-OB_DAAC&pg\[0\]\[v\]=f&pg\[0\]\[qt\]=2018-02-11T00%3A00%3A00.000Z%2C2018-03-14T23%3A59%3A59.999Z&pg\[0\]\[oo\]=true&pg\[0\]\[id\]=*.DAY.SST.nc&pg\[0\]\[gsk\]=-start_date&sb\[0\]=-55.81%2C-8.00%2C-22.00%2C13.68&lat=2.84&long=-38.33447368421053&zoom=4.945343947968838). In case the filter options in the link fail, enter the time range 2/11/2018 to 3/14/2018, the spatial range (-8.00 S, -55.81 W) to (13.68 N, --22.00 E), and the granule ID string `*.DAY.SST.nc`. This download should be 32 netCDF files.

- Similarly, long-wavelength nighttime sea surface temperatures come from [this page](https://search.earthdata.nasa.gov/search/granules?p=C1615934256-OB_DAAC&pg\[0\]\[v\]=f&pg\[0\]\[qt\]=2018-02-11T00%3A00%3A00.000Z%2C2018-03-14T23%3A59%3A59.999Z&pg\[0\]\[id\]=*.DAY.NSST.nc&pg\[0\]\[gsk\]=-start_date&sb\[0\]=-55.81%2C-8.00%2C-22.00%2C13.68&lat=2.84&long=-38.33447368421053&zoom=4.945343947968838) with the granule ID string `*.DAY.NSST.nc` instead. This download should be 31 netCDF files (2/16/2018 is missing in this set).
