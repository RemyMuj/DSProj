### Imports ###
import numpy as np
import pandas as pd

import plots  # Custom plotting for geostats purposes
import gsmodels  # Code for geostats analysis
import statsmodels.api as sm

import pickle
import sys

### Directories and Constants ###
datadir = "../data/processed/"
modeldir = "../models/"
resultsdir = "../results/"

TARGETVAR = "N2_fix"
TARGETNAME = "Nitrogen Fixed"
TARGETABREV = "N2"
INTERPSCALE = 0.1  # cell height/width in interpolation grid
CALCMAP = True  # Save(T) or Load(F) kriging map data from file
VERBOSE = True
DEBUG = False  # Plot kriging maps differently

VARIOBINS = 6  # Number of bins to put variogram in
WLSOPTMETHOD = "Powell"  # WLS Optimizer for variogram fitting

### Intake commandline arguments ###
if len(sys.argv) != 4 and len(sys.argv) != 7:
    print(
        f"Correct Usage:{sys.argv[0]} (model file name) (model name) (model abbrev) [target column name] [target name] [target abbrev]"
    )
    exit()
MODELFILE = sys.argv[1]
MODELNAME = sys.argv[2]
MODELABREV = sys.argv[3]
if len(sys.argv) > 4:
    TARGETVAR = sys.argv[4]
    TARGETNAME = sys.argv[5]
    TARGETABREV = sys.argv[6]

### Load Full Data & Trained Model Residuals ###
# Full Data
fullData = pd.read_csv(datadir + "data.csv")

# Get Model Residuals
with open(modeldir + MODELFILE, "rb") as f:
    model = pickle.load(f)
if VERBOSE:
    print(f"Model Object Type: {type(model)}")

if MODELABREV == "log":  # Statsmodels being weird
    temp = sm.add_constant(fullData[["temp", "Fe", "P"]].to_numpy())
    fullData["res"] = fullData[TARGETVAR] - model["model"].predict(
        model["results"].params, temp
    )
else:  # Regular prediction
    fullData["res"] = fullData[TARGETVAR] - model.predict(fullData[["temp", "Fe", "P"]])
resData = fullData[["Longitude", "Latitude", "res"]]

### Setup for Variogram Calculations ###
# Setup Coordinates
longmin, longmax = np.amin(resData["Longitude"]), np.amax(resData["Longitude"])
longcoords = np.arange(longmin, longmax, INTERPSCALE)

latmin, latmax = np.amin(resData["Latitude"]), np.amax(resData["Latitude"])
latcoords = np.arange(latmin, latmax, INTERPSCALE)

dim = (len(longcoords), len(latcoords))

# Place residuals onto interpolation grid
resGrid = np.full(dim, np.nan)
resIndices = []
for _, row in resData.iterrows():
    longIndex = int(
        np.round((dim[0] - 1) * (row["Longitude"] - longmin) / (longmax - longmin))
    )
    latIndex = int(
        np.round((dim[1] - 1) * (row["Latitude"] - latmin) / (latmax - latmin))
    )
    resIndices.append((longIndex, latIndex))
    resGrid[longIndex, latIndex] = row["res"]

### Get Variogram Cloud ###
lags, gammas, npairs = gsmodels.getEmpVario(
    resGrid,
    (longcoords, latcoords),
    [0, 1],  # axes long which the coordinates apply
    VARIOBINS,  # number of fixed width bins
    graph=True,
    graphTitle=f"{MODELNAME} {TARGETNAME} Residuals",
    graphFilename=resultsdir + f"graph_{MODELABREV}_{TARGETABREV}_varIso",
)

### Fit Isotropic Variogram Models ###
gaussParamsGuess = [2.5, 15, 0.01]
gaussParams, fval = gsmodels.fitVarFun(
    gaussParamsGuess,
    lags,
    gammas,
    npairs,
    lambda params, lag: gsmodels.varfun_basic(params, lag, 0),
    method=WLSOPTMETHOD,
)
gaussModel = lambda x: gsmodels.varfun_basic(gaussParams, x, 0)
if VERBOSE:
    print(f"Gaussian Variogram Loss = {fval:.5e}")

expParamsGuess = [2.5, 15, 0.01]
expParams, fval = gsmodels.fitVarFun(
    expParamsGuess,
    lags,
    gammas,
    npairs,
    lambda params, lag: gsmodels.varfun_basic(params, lag, 1),
    method=WLSOPTMETHOD,
)
expModel = lambda x: gsmodels.varfun_basic(expParams, x, 1)
if VERBOSE:
    print(f"Exponential Variogram Loss = {fval:.5e}")

plots.plot_varioFit(
    lags,
    gammas,
    npairs,
    [gaussModel, expModel],
    ["Gaussian", "Exponential"],
    "Semivariance",
    f"{MODELNAME} {TARGETNAME} Isotropic Fits",
    resultsdir + f"graph_{MODELABREV}_{TARGETABREV}_varIsoModels",
)

### Get Kriging Maps ###
## Choose Variogram Model
chosenModelName = "Isotropic Exponential Variogram"
chosenModel = gsmodels.GSBasic(expParams, 1, name=chosenModelName, useCovar=False)
chosenModel.setData(resGrid, (longcoords, latcoords), (0, 1))

## Set optional arguments
krig_args = {}
krig_interp_kwargs = {
    "hval": longcoords,
    "hrange": np.linspace(longmin, longmax, 6),
    "hlabels": [f"{x:.2f}" + r"$^\circ$" for x in np.linspace(longmin, longmax, 6)],
    "haxis": 0,
    "hvarname": "Longitude",
    "vval": latcoords,
    "vrange": np.linspace(latmin, latmax, 6),
    "vlabels": [f"{x:.2f}" + r"$^\circ$" for x in np.linspace(latmin, latmax, 6)],
    "vaxis": 1,
    "vvarname": "Latitude",
}

## Calculate/Load Kriging map data
kmean, kvar = gsmodels.getKrigingMap(
    chosenModel,
    longcoords,
    latcoords,
    load=(not CALCMAP),
    save=(CALCMAP),
    filename=resultsdir + f"{MODELABREV}_{TARGETABREV}_ok",
    debug=DEBUG,
    **krig_args,
)

## Graph Kriging maps
if kmean.size > 0:
    # Residual Interpolation
    plots.graphKrigMaps(
        resGrid,
        kmean,
        kvar,
        np.nanmean(kmean),
        filename=resultsdir + f"graph_{MODELABREV}_{TARGETABREV}_ok",
        graphTitle=f"{TARGETNAME} Kriging Results",
        graphSubTitle=f"({MODELNAME} Residuals, {chosenModelName})",
        original=(resGrid if DEBUG else []),
        original_points=(resIndices if DEBUG else []),
        original_check=DEBUG,
        # logvar=True, # Apply log to variance map
        **krig_interp_kwargs,
    )
