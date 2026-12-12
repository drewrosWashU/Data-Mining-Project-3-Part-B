# CSE5104 Project 3, Part B: Predicting Divvy Trip Duration

Novel Technique: XGBoost. <br>
Course Baselines: Decision Tree and Random Forest.

## Setup
1. Download the October 2026 trip data from https://divvybikes.com/system-data
2. Unzip it and place `202610-divvy-tripdata.csv` in the same folder as `partB.py`
3. Install dependencies: `python3 -m pip install -r requirements.txt` (Python 3.15.2)

## Run
`python3 partB.py`

The full run takes a while because of the grid searches (Random Forest is the slowest).

## Code sections
1. Data Preprocessing
2. Baseline Evaluation
3. Novel Technique Fitting (XGBoost)
4. Final Hold-Out Test Evaluation
5. Error and Failure-Mode Inspection
