### Imports ###
import sys
import numpy as np
import pandas as pd
import plots
import gsmodels

### Intake commandline argument ###
if len(sys.argv) != 2:
    print(f"Correct Usage:{sys.argv[0]} [trained model filepath]")
    exit()
modelpath = sys.argv[1]

### Directories ###
datadir = "../data/processed/"

### Load Full Data & Trained Model ###
fullData = pd.read_csv(datadir + "data.csv")
# model = ?

### Setup for Variogram Calculations ###
# dim = (5, 5)
longcoords = np.unique_counts(fullData["Longitude"]).values
latcoords = np.unique_counts(fullData["Latitude"]).values

### Get Variogram Cloud (WIP) ###
"""
lags, gammas, npairs = models.getEmpVario(
    bestTimeSlice,
    (latcoords, altcoords),
    [0, 1],
    10,
    graph=True,
    graphTitle="Residuals Variogram Cloud",
    graphFilename="graph_varIso",
)
"""

### Fit Variogram Models (WIP) ###
"""
gaussParams, _ = models.fitVario([0.6, 100, 0.2], lags, vars, npairs, 0)
expParams, _ = models.fitVario([0.6, 100, 0.2], lags, vars, npairs, 1)
# sineParams, _ = models.fitVario([1, 1, 0], lags, vars, npairs, 2)
powerParams, _ = models.fitVario([0.002, 1.5, 0.03], lags, vars, npairs, 3)

gaussModel = lambda x: models.vario(gaussParams, x, 0)
expModel = lambda x: models.vario(expParams, x, 1)
# sineModel = lambda x: models.vario(sineParams, x, 2)
powerModel = lambda x: models.vario(powerParams, x, 3)

plots.plot_varioFit(
    lags,
    vars,
    npairs,
    [gaussModel, expModel, powerModel],
    ["Gaussian", "Exponential", "Power"],
    "Semivariance",
    f"Isotropic fits for {bestTimeStr}",
    "graph_varIsoModel",
)
"""

### Get Station-Paired Variogram Cloud (WIP) ###
# BLANK

### Fit Station-Paired Variogram Models (WIP) ###
"""
gaussParams, _ = models.fitVario([0.6, 100, 0.2], lags, vars, npairs, 0)
expParams, _ = models.fitVario([0.6, 100, 0.2], lags, vars, npairs, 1)
# sineParams, _ = models.fitVario([1, 1, 0], lags, vars, npairs, 2)
powerParams, _ = models.fitVario([0.002, 1.5, 0.03], lags, vars, npairs, 3)

gaussModel = lambda x: models.vario(gaussParams, x, 0)
expModel = lambda x: models.vario(expParams, x, 1)
# sineModel = lambda x: models.vario(sineParams, x, 2)
powerModel = lambda x: models.vario(powerParams, x, 3)

plots.plot_varioFit(
    lags,
    vars,
    npairs,
    [gaussModel, expModel, powerModel],
    ["Gaussian", "Exponential", "Power"],
    "Semivariance",
    f"Isotropic fits for {bestTimeStr}",
    "graph_varIsoModel",
)
"""

### Get Kriging Maps ###
"""
kmeanan, kvar = gsmodels.getKrigingMap(
    model,
    krig_hcoords,
    krig_vcoords,
    load=(not calc),
    save=(calc),
    filename=f"{chosenvarname}_{methodname}_{modelname}{slice_suffix}{extra_suffix}_{fitmodelname}",
    debug=DEBUG,
    **krig_args,
)

## Graphing
if graph and kmean.size > 0:
    # Residual Interpolation
    plots.graphKrigMaps(
        data_ds,
        kmean,
        kvar,
        np.nanmean(kmean),
        filename=f"graph_{chosenvarname}_{methodname}_{modelname}{slice_suffix}{extra_suffix}_{fitmodelname}",
        graphTitle=f"{methodname_long} Results",
        graphSubTitle=f"({slice_string},  {fitmodelname_long},  {modelname_long}{extra_string})",
        original=(res if DEBUG else []),
        original_points=(points if DEBUG else []),
        original_check=DEBUG,
        logvar=logvar,
        **krig_interp_kwargs,
    )

    # Full Interpolation
    if predictor is not None:
        pred = predictor.predict(krig_points).reshape(np.shape(kmean))
        plots.graphKrigMaps(
            data_ds,
            kmean + pred,
            kvar,
            np.nanmean(kmean + pred),
            filename=f"graph_{chosenvarname}_{methodname}_{modelname}{slice_suffix}{extra_suffix}_{fitmodelname}Full",
            meanLabel="Kriging Mean + Trend",
            graphTitle=f"{methodname_long} Interpolation",
            graphSubTitle=f"({slice_string},  {fitmodelname_long},  {modelname_long}{extra_string})",
            logvar=logvar,
            **krig_interp_kwargs,
        )

    # Close Figures
    plt.close("all")
"""
