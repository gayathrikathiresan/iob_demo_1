# Mule Account Detection and AML Compliance

This project implements a machine learning model to detect mule accounts in financial transactions using graph-based features and RandomForest classifier, inspired by Cluster-GCN approach.

## Features

- Data preprocessing: Clean and aggregate transaction data.
- Graph feature extraction: Degree, PageRank, etc.
- Model training: RandomForest for classification.
- API: Flask-based API for predictions.

## Setup

1. Create virtual environment and install dependencies:
   - pandas
   - networkx
   - scikit-learn
   - joblib
   - flask

2. Run preprocessing: `python preprocess.py`

3. Train model: `python train.py`

4. Run API: `python app.py`

## API Usage

- GET / : Home page
- GET /predict/<account_id> : Predict if account is mule

Example: http://localhost:5000/predict/ACC0002191

Response: {"account_id": "ACC0002191", "prediction": "Mule", "probability": 1.0}

## Model Performance

Accuracy: 1.0000, Precision: 1.0000, Recall: 1.0000, F1: 1.0000

## Architecture

- Nodes: Accounts with features (type, branch, aggregated transaction stats, graph metrics)
- Edges: Transactions
- Model: RandomForest on graph features (equivalent to GCN features)