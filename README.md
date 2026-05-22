Multi-Model Agricultural Intelligence System
===========================================

Overview
--------
This project is a desktop decision-support system for smart agriculture. It trains three machine learning models on a crop recommendation dataset and then provides an interactive GUI to:
- Recommend a crop (Decision Tree Classifier)
- Segment soil into zones (KMeans Clustering)
- Predict yield (Linear Regression with a simulated yield target)

The GUI collects soil and climate parameters and shows predictions alongside model visualizations.

Project Structure
-----------------
.
LICENSE
README.md
requirements.txt
data/
  Crop_recommendation.csv
models/
results/
src/
  gui.py
  models.py
  preprocessing.py
  utils.py

How It Works
------------
1) Data preprocessing (src/preprocessing.py)
	- Loads the dataset
	- Inspects data, detects outliers, scales features
	- Saves scaler and EDA plots
2) Model training (src/models.py)
	- Trains Decision Tree, KMeans, and Linear Regression
	- Saves model artifacts to models/
	- Saves evaluation plots to results/
3) GUI inference (src/gui.py)
	- Loads saved models and artifacts
	- Accepts user inputs
	- Displays predictions and embedded plots

Setup
-----
1) Create and activate a Python environment (recommended)
2) Install dependencies:
	pip install -r requirements.txt
3) (Optional) Add a background image:
	Place a farm image at data/farm_bg.jpg (or data/farm_bg.jpeg)

Run
---
1) Train and save models (run once):
	python src/models.py

2) Launch the GUI:
	python src/gui.py

Outputs
-------
Models saved to:
- models/decision_tree.pkl
- models/kmeans.pkl
- models/linear_regression.pkl
- models/scaler.pkl
- models/label_encoder.pkl
- models/pca.pkl

Plots saved to results/:
- results/eda_crop_distribution.png
- results/eda_correlation_matrix.png
- results/dt_feature_importance.png
- results/kmeans_elbow.png
- results/kmeans_cluster_scatter.png
- results/lr_residual_analysis.png

Notes
-----
- The dataset does not include a real yield column. A realistic yield target is simulated in src/models.py for the regression model.
- If you update the dataset or preprocessing, re-run python src/models.py.

Requirements
------------
See requirements.txt for pinned versions:
- pandas
- numpy
- scikit-learn
- matplotlib
- joblib
- seaborn

License
-------
See LICENSE.
