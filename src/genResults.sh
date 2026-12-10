#!/bin/bash

## Setup Constants
OUTPUT="output.txt"
RESULTSDIR="../results"
SRCDIR=""

OUTPUT="$RESULTSDIR/$OUTPUT"

## Reset Results Folder
rm $RESULTSDIR/*
echo >$OUTPUT

## Rerun Data-Processing
echo "Data Processing:" >>$OUTPUT
echo "#################" >>$OUTPUT
echo "dataproc.py:" >$OUTPUT
python3 ./${SRCDIR}dataproc.py >>$OUTPUT

echo "Data Processing Finished."

## Run Nitrogen Results
echo "" >>$OUTPUT
echo "Nitrogen Results:" >>$OUTPUT
echo "#################" >>$OUTPUT
# Prediction Models
echo "regression.py:" >>$OUTPUT
python3 ./${SRCDIR}regression.py "N2_fix" N2 >>$OUTPUT

echo "Nitrogen Regression Finished."

# Spatial Analysis
echo "" >>$OUTPUT
echo "spatial.py:" >>$OUTPUT
python3 ./${SRCDIR}spatial.py "lin_N2.pkl" "Linear Regression" lin "N2_fix" "Nitrogen Fixed" N2 >>$OUTPUT
python3 ./${SRCDIR}spatial.py "log_N2.pkl" "Logistic Regression" log "N2_fix" "Nitrogen Fixed" N2 >>$OUTPUT
#python3 ./${SRCDIR}spatial.py "theory_N2.pkl" "Theoretical Model" theory "N2_fix" "Nitrogen Fixed" N2 >>$OUTPUT
python3 ./${SRCDIR}spatial.py "tree_N2.pkl" "Decision Tree" tree "N2_fix" "Nitrogen Fixed" N2 >>$OUTPUT
python3 ./${SRCDIR}spatial.py "rf_N2.pkl" "Random Forest" rf "N2_fix" "Nitrogen Fixed" N2 >>$OUTPUT

echo "Nitrogen Spatial Analysis Finished."

## Run Carbon Results
echo "" >>$OUTPUT
echo "Carbon Results:" >>$OUTPUT
echo "#################" >>$OUTPUT
# Prediction Models
echo "regression.py:" >>$OUTPUT
python3 ./${SRCDIR}regression.py "C_fix" C >>$OUTPUT

echo "Carbon Regression Finished."

# Spatial Analysis
echo "" >>$OUTPUT
echo "spatial.py:" >>$OUTPUT
python3 ./${SRCDIR}spatial.py "lin_C.pkl" "Linear Regression" lin "C_fix" "Carbon Fixed" C >>$OUTPUT
python3 ./${SRCDIR}spatial.py "log_C.pkl" "Logistic Regression" log "C_fix" "Carbon Fixed" C >>$OUTPUT
#python3 ./${SRCDIR}spatial.py "theory_C.pkl" "Theoretical Model" theory "C_fix" "Carbon Fixed" C >>$OUTPUT
python3 ./${SRCDIR}spatial.py "tree_C.pkl" "Decision Tree" tree "C_fix" "Carbon Fixed" C >>$OUTPUT
python3 ./${SRCDIR}spatial.py "rf_C.pkl" "Random Forest" rf "C_fix" "Carbon Fixed" C >>$OUTPUT

echo "Carbon Spatial Analysis Finished"
