### Imports ###
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
import statsmodels.api as sm
from statsmodels.genmod.families.links import Logit as LogRegLink
from chemModel import ChemModel as cm  # Custom Theory Model
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
import sklearn.model_selection as skmod

import pickle
import sys

### Directories and Constants ###
datadir = "../data/processed/"
modeldir = "../models/"
resultsdir = "../results/"

TARGETVAR = "N2_fix"
TARGETABREV = "N2"
TUNING = True  # Will tune hyperparameters (expensive) instead of using in-place values
PERSTATION = False  # Run and show per-station fitted param values
RNGSEED = 42
SHOWPLOTS = False
VERBOSE = True

### Intake optional commandline arguments ###
if len(sys.argv) > 1:
    if len(sys.argv) != 3:
        print(f"Correct Usage:{sys.argv[0]} [Target column name] [Target abrev]")
        exit()
    TARGETVAR = sys.argv[1]
    TARGETABREV = sys.argv[2]

rng = np.random.default_rng(seed=42)

### Train/Test Data Splits ###
# Load data without NaN rows
ds = pd.read_csv(datadir + "data.csv")

if VERBOSE:
    print(
        f'Removed {len(ds[np.isnan(ds[TARGETVAR])].index)} row(s) with missing "{TARGETVAR}" value.'
    )
ds = ds.drop(ds[np.isnan(ds[TARGETVAR])].index)
ds = ds.reset_index()

n = np.shape(ds)[0]
ns = len(np.unique_counts(ds["Station"]).values)

## Random Data Split
trainInd = rng.choice(np.arange(n), round(n * 0.8), replace=False)
testInd = np.delete(np.arange(n), trainInd)

# Redo index choice until both train and test have atleast 1 sample per a location
while (
    len(np.unique(ds.loc[trainInd, "Station"])) < ns
    or len(np.unique(ds.loc[testInd, "Station"])) < ns
):
    trainInd = rng.choice(np.arange(n), round(n * 0.8), replace=False)
    testInd = np.delete(np.arange(n), trainInd)

## Make train/test images and labels
x_train = ds.loc[trainInd, ["temp", "Fe", "P"]]
y_train = ds.loc[trainInd, TARGETVAR]
x_test = ds.loc[testInd, ["temp", "Fe", "P"]]
y_test = ds.loc[testInd, TARGETVAR]

## Make per-station divisions of training set
if PERSTATION:
    stat = []
    x_train_stat = []
    y_train_stat = []
    for s in np.unique_counts(ds["Station"]).values:
        si = ds[ds["Station"] == s].index
        si = si[np.isin(si, trainInd)]

        stat.append(s)
        x_train_stat.append(ds.loc[si, ["temp", "Fe", "P"]])
        y_train_stat.append(ds.loc[si, TARGETVAR])

if VERBOSE:
    n_train = len(trainInd)
    n_test = n - n_train
    print(f"{n_train} training sample(s).")
    print(f"{n_test} test sample(s).")


### Train Linear Regression Model ###
print(f"\nLinear Regression:\n{'=' * 32}")
# Fit Model
linModel = LinearRegression().fit(x_train, y_train)

# Report Training Results
print(f"Fitted Parameters = {linModel.intercept_:.8e}, {linModel.coef_}")
print(f"Training R^2 = {linModel.score(x_train, y_train)}")
print(f"Test R^2 = {linModel.score(x_test, y_test)}\n")

# Report Per-Station Fits
if PERSTATION:
    tempModel = LinearRegression()
    for i in range(ns):
        tempModel.fit(x_train_stat[i], y_train_stat[i])
        print(
            f"Station {stat[i]} params = {tempModel.intercept_:8e}, {tempModel.coef_}"
        )


### Train Logistic Regression Model ###
print(f"\nLogistic Regression:\n{'=' * 32}")
# Fit Model
x_train_intercept = sm.add_constant(x_train)
logRegConfig = sm.families.Binomial(LogRegLink(), check_link=True)
logModel = sm.GLM(y_train, x_train_intercept, family=logRegConfig)
logRes = logModel.fit()

# Report Training Results
print(logRes.summary())
print(f"Fitted Parameters = {logRes.params}")
print(f"Training log-likelihood = {logRes.llf}")
x_test_intercept = sm.add_constant(x_test)
tempModel = sm.GLM(y_test, x_test_intercept, family=logRegConfig)
print(f"Test Log-Likelihood = {tempModel.loglike(logRes.params)}\n")

# Report Per-Station Fits
if PERSTATION:
    for i in range(ns):
        tempModel = sm.GLM(
            y_train_stat[i],
            sm.add_constant(x_train_stat[i]),
            family=logRegConfig,
        )
        tempRes = tempModel.fit()
        print(f" > Station {stat[i]} params = {tempRes.params}")


"""
### Train Theory Model ### (WIP)
print(f"\nTheoretical Model:\n{'=' * 32}")
# Fit Model
theoryModel = cm(nr=2).fit(x_train, y_train)

# Report Training Results
print(f"Fitted Parameters = {linModel.coef_}")
print(f"Training loss = {linModel.score(x_train, y_train)}")
print(f"Test loss = {linModel.score(x_test, y_test)}")


# Loss history graph
fig, ax = plt.subplots()
fig.suptitle("Theory Model Training History")

ax.plot(np.arange(1, epochsTrained + 1), lossHist_train, label="Training Data")
ax.plot(np.arange(1, epochsTrained + 1), lossHist_test, label="Test Data")
ax.set_xlabel("Epochs")
ax.set_ylabel("Loss")
ax.legend()

fig.savefig(resultsdir + f"graph_theory_{TARGETABREV}_training.png")
if SHOWPLOTS:
    fig.show()

# Report Per-Station Fits
if PERSTATION:
    tempModel = LinearRegression()
    for i in range(ns):
        tempModel.fit(x_train_stat[i], y_train_stat[i])
        print(f" > Station {stat[i]} params = {tempModel.coef_}")
"""


### Train Decision Tree Regression Model ###
print(f"\nDecision Tree Regression:\n{'=' * 32}")
# Tune Hyperparameters
hyperParams = {
    "ccp_alpha": 3.3754208501919073e-10,  # Coefficient for tree size penalty
}  # Default Values
treeModel = DecisionTreeRegressor(random_state=RNGSEED, **hyperParams)

if TUNING:
    path = treeModel.cost_complexity_pruning_path(x_train, y_train)
    param_grid = {"ccp_alpha": path.ccp_alphas}
    treeCV = skmod.GridSearchCV(
        treeModel, param_grid, cv=5, scoring="neg_mean_squared_error"
    )
    treeCV.fit(x_train, y_train)

    hyperParams = treeCV.best_params_
    treeModel = treeCV.best_estimator_

    if VERBOSE:
        print(f"Grid Search Values:")
        for key, value in param_grid.items():
            print(f" > {key}: {value}")

print(f"Hyperparameter Values:")
for key, value in hyperParams.items():
    print(f" > {key} = {value}")

# Fit Model
treeModel = treeModel.fit(x_train, y_train)

# Report Training Results
print(f"\nFitted Tree Depth = {treeModel.get_depth()}")
print(f"Fitted Number of Leaves = {treeModel.get_n_leaves()}")
print(f"Training R^2 = {treeModel.score(x_train, y_train)}")
print(f"Test R^2 = {treeModel.score(x_test, y_test)}")


### Train Random Forest Regression Model ###
print(f"\nRandom Forest Regression:\n{'=' * 32}")
# Tune Hyperparameters
hyperParams = {
    "ccp_alpha": 1.519911082952933e-09,  # Coefficient for tree size penalty
    "n_estimators": 5,  # Number of trees in Forest
    "max_features": "sqrt",  # Predictors used per tree
    # "oob_score": True,  # Use Out-Of Bag Validation Scoring
}  # Default Values
rfModel = RandomForestRegressor(random_state=RNGSEED, **hyperParams)

if TUNING:
    param_grid = {
        "ccp_alpha": 10 ** np.linspace(-10, -1, 100),
        "n_estimators": range(2, 15),
    }
    rfCV = skmod.GridSearchCV(
        rfModel, param_grid, cv=5, scoring="neg_mean_squared_error"
    )
    rfCV.fit(x_train, y_train)

    hyperParams["ccp_alpha"] = rfCV.best_params_["ccp_alpha"]
    hyperParams["n_estimators"] = rfCV.best_params_["n_estimators"]
    rfModel = rfCV.best_estimator_

    if VERBOSE:
        print(f"Grid Search Values:")
        for key, value in param_grid.items():
            print(f" > {key}: {value}")

print(f"Hyperparameter Values:")
for key, value in hyperParams.items():
    print(f" > {key} = {value}")

# Fit Model
rfModel = rfModel.fit(x_train, y_train)

# Report Training Results
print(f"\nTraining R^2 = {rfModel.score(x_train, y_train)}")
print(f"Test R^2 = {rfModel.score(x_test, y_test)}")

# Plot Feature Importance
fig, ax = plt.subplots()
ax.barh(np.arange(np.shape(x_train)[1]), rfModel.feature_importances_)
ax.set_yticks(np.arange(np.shape(x_train)[1]))
ax.set_yticklabels(["Incubation\nTemperature", "P Added", "Fe Added"])
ax.set_xlabel("Feature Importance")
fig.savefig(resultsdir + f"graph_rf_importance.png")


### Save Trained Models ###
with open(modeldir + f"lin_{TARGETABREV}.pkl", "wb") as f:
    pickle.dump(linModel, f)

logSav = {"model": logModel, "results": logRes}
with open(modeldir + f"log_{TARGETABREV}.pkl", "wb") as f:
    pickle.dump(logSav, f)

# with open(modeldir + f"theory_{TARGETABREV}.pkl", "wb") as f:
#    pickle.dump(theoryModel, f)

with open(modeldir + f"tree_{TARGETABREV}.pkl", "wb") as f:
    pickle.dump(treeModel, f)

with open(modeldir + f"rf_{TARGETABREV}.pkl", "wb") as f:
    pickle.dump(rfModel, f)
