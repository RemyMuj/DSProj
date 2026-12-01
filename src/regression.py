### Imports ###
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
import statsmodels.api as sm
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
PERSTATION = True  # Run and show per-station fitted param values
RNGSEED = 42
SHOWPLOTS = True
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
ds.drop(ds[np.isnan(ds[TARGETVAR])].index, inplace=True)
ds.reset_index(inplace=True)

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
print(f"Fitted Parameters = {linModel.coef_}")
print(f"Training loss = {linModel.score(x_train, y_train)}")
print(f"Test loss = {linModel.score(x_test, y_test)}")

# Report Per-Station Fits
if PERSTATION:
    tempModel = LinearRegression()
    for i in range(ns):
        tempModel.fit(x_train_stat[i], y_train_stat[i])
        print(f"Station {stat[i]} params = {tempModel.coef_}")


### Train Logistic Regression Model ### (WIP)
print(f"\nLogistic Regression:\n{'=' * 32}")
# Fit Model
logModel = LinearRegression().fit(x_train, y_train)

# Report Training Results
print(f"Fitted Parameters = {linModel.coef_}")
print(f"Training loss = {linModel.score(x_train, y_train)}")
print(f"Test loss = {linModel.score(x_test, y_test)}")

# Report Per-Station Fits
if PERSTATION:
    tempModel = LinearRegression()
    for i in range(ns):
        tempModel.fit(x_train_stat[i], y_train_stat[i])
        print(f"Station {stat[i]} params = {tempModel.coef_}")


### Train Theory Model ### (WIP)
print(f"\nTheoretical Model:\n{'=' * 32}")
# Fit Model
theoryModel = cm(nr=2).fit(x_train, y_train)

# Report Training Results
print(f"Fitted Parameters = {linModel.coef_}")
print(f"Training loss = {linModel.score(x_train, y_train)}")
print(f"Test loss = {linModel.score(x_test, y_test)}")

"""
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
"""

# Report Per-Station Fits
if PERSTATION:
    tempModel = LinearRegression()
    for i in range(ns):
        tempModel.fit(x_train_stat[i], y_train_stat[i])
        print(f"Station {stat[i]} params = {tempModel.coef_}")


### Train Decision Tree Regression Model ### (WIP)
print(f"\nDecision Tree Regression:\n{'=' * 32}")
# Tune Hyperparameters (WIP)
treeModel = DecisionTreeRegressor(random_state=RNGSEED)
# GridSearch

# Fit Tuned Model
treeModel = treeModel.fit(x_train, y_train)

# Report Training Results
print(f"Fitted Parameters = {linModel.coef_}")
print(f"Training loss = {linModel.score(x_train, y_train)}")
print(f"Test loss = {linModel.score(x_test, y_test)}")

# Report Per-Station Fits
if PERSTATION:
    tempModel = LinearRegression()
    for i in range(ns):
        tempModel.fit(x_train_stat[i], y_train_stat[i])
        print(f"Station {stat[i]} params = {tempModel.coef_}")


### Train Random Forest Regression Model ### (WIP)
print(f"\nRandom Forest Regression:\n{'=' * 32}")
# Tune Hyperparameters (WIP)
rfModel = RandomForestRegressor(random_state=RNGSEED)
# GridSearch

# Fit Model
rfModel = rfModel.fit(x_train, y_train)

# Report Training Results
print(f"Fitted Parameters = {linModel.coef_}")
print(f"Training loss = {linModel.score(x_train, y_train)}")
print(f"Test loss = {linModel.score(x_test, y_test)}")

# Report Per-Station Fits
if PERSTATION:
    tempModel = LinearRegression()
    for i in range(ns):
        tempModel.fit(x_train_stat[i], y_train_stat[i])
        print(f"Station {stat[i]} params = {tempModel.coef_}")


### Save Trained Models ###
with open(modeldir + f"lin_{TARGETABREV}.pkl", "wb") as f:
    pickle.dump(linModel, f)

with open(modeldir + f"log_{TARGETABREV}.pkl", "wb") as f:
    pickle.dump(logModel, f)

with open(modeldir + f"theory_{TARGETABREV}.pkl", "wb") as f:
    pickle.dump(theoryModel, f)

with open(modeldir + f"tree_{TARGETABREV}.pkl", "wb") as f:
    pickle.dump(treeModel, f)

with open(modeldir + f"rf_{TARGETABREV}.pkl", "wb") as f:
    pickle.dump(rfModel, f)
