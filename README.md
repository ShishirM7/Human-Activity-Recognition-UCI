# Human Activity Recognition (UCI)

## Overview
This repository provides a complete machine learning workflow to classify human activities using sensor signals from smartphone accelerometers and gyroscopes. Utilizing the UCI Human Activity Recognition dataset, the project transforms noisy multi-axis time-series data into feature matrices to accurately predict physical movements such as walking, sitting, and standing.

## Features
* Time-series signal filtering and feature extraction across time and frequency domains.
* Multi-class classification pipelines evaluating traditional machine learning models.
* Data normalization, feature selection, and dimensionality reduction.
* Automated metrics generation including confusion matrices and classification reports.

## Technologies
* Programming Language: Python
* Machine Learning & Data: Scikit-learn, Pandas, NumPy
* Visualization: Matplotlib, Seaborn

## Project Structure
```text
Human-Activity-Recognition-UCI/
├── data/               # UCI HAR dataset directory
├── notebooks/          # Exploratory analysis and feature extraction
├── src/                # Preprocessing and model scripts
└── requirements.txt    # Project dependencies
```

## Results
* High multi-class classification accuracy across six standard human activity classes.
* Effective distinction between static activities (sitting/standing) and dynamic activities (walking/stairs).

## Future Improvements
* Integration of deep learning architectures (e.g., 1D CNNs or LSTMs) directly on raw sensor signals.
* Real-time stream processing interface for live sensor predictions.
