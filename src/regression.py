### Imports ###
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from chemModel import ChemModel as cm
from sklearn.tree import DecisionTreeRegressor

### Directories and Constants ###
datadir = "../data/processed/"
modeldir = "../models/"
resultsdir = "../results/"

TARGETVAR = "N2"
RNGSEED = 42
SHOWPLOTS = True
VERBOSE = True

rng = np.random.default_rng(seed=42)

### Train/Test Data Splits ###
ds = pd.read_csv(datadir + "data.csv")
n = np.shape(ds)[0]
ns = len(np.unique_counts(ds["Station"]).values)

## Random Data Split
trainInd = rng.choice(np.arange(n), round(n * 0.8), replace=False)
trainMask = np.array([index in trainInd for index in range(n)])
testMask = trainMask == False

# Redo index choice until both train and test have atleast 1 sample per a location
while (
    len(np.unique(ds.loc[trainMask, "Station"])) < ns
    or len(np.unique(ds.loc[testMask, "Station"])) < ns
):
    trainInd = rng.choice(np.arange(n), round(n * 0.8), replace=False)
    trainMask = np.array([index in trainInd for index in range(n)])
    testMask = trainMask == False

## Make train/test images and labels
x_train = ds[trainMask, ["temp", "Fe", "P"]]
y_train = ds[trainMask, TARGETVAR]
x_test = ds[testMask, ["temp", "Fe", "P"]]
y_test = ds[testMask, TARGETVAR]

if VERBOSE:
    n_train = len(trainInd)
    n_test = n - n_train
    print(f"{n_train} training sample(s).")
    print(f"{n_test} test sample(s).")

### Train Baseline Model ###
print(f"Theoretical Model:\n{'=' * 32}")
# Training
model1 = cm(nr=2)
epochsTrained = 10
lossHist_train, lossHist_test = model1.fit(
    x_train, y_train, epochs=epochsTrained, valX=x_test, valy=y_test, verbose=VERBOSE
)

# Loss history graph
fig, ax = plt.subplots()
fig.suptitle("Theory Model Training History")

ax.plot(np.arange(1, epochsTrained + 1), lossHist_train, label="Training Data")
ax.plot(np.arange(1, epochsTrained + 1), lossHist_test, label="Test Data")
ax.set_xlabel("Epochs")
ax.set_ylabel("Loss")
ax.legend()

fig.savefig(resultsdir + f"graph_{TARGETVAR}_theory_training.png")
if SHOWPLOTS:
    fig.show()

### Train Decision Tree Model ###
# BLANK

### Train ??? ###
# BLANK

### Save Trained Models ###
# BLANK
