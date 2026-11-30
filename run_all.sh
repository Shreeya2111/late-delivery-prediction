#!/bin/bash
# runs everything from the raw csv files, takes about 25 minutes on a laptop
set -e
cd "$(dirname "$0")"
# warnings from libraries print file paths into the notebook outputs, I do not want those in the repo
export PYTHONWARNINGS=ignore
python src/make_features.py
python -m pytest -q tests
for nb in 1_cleaning_and_checks 2_eda 3_making_features 4_models 5_shap_and_business 6_second_try; do
    jupyter nbconvert --to notebook --execute --inplace notebooks/$nb.ipynb
done
