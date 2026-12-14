# MLOps Recommender

Système de recommandation de films sur MovieLens 1M (TP1 MLOps).
Modèle actuel : baseline « moyenne par film » (SVD prévu ensuite), évaluée par RMSE.

## Structure

    src/        data, features, models, serving, monitoring
    data/       raw, processed, features (non versionnées)
    models/     modèles entraînés et métriques
    tests/      unit, integration
    configs/    config.yaml
    notebooks/  exploration

## Installation (Python 3.9+)

    python -m venv venv
    source venv/bin/activate        # Windows : venv\Scripts\activate
    pip install -r requirements.txt

## Données

Linux / Mac :

    wget https://files.grouplens.org/datasets/movielens/ml-1m.zip
    unzip ml-1m.zip -d data/raw/

Windows (PowerShell) :

    Invoke-WebRequest https://files.grouplens.org/datasets/movielens/ml-1m.zip -OutFile ml-1m.zip
    Expand-Archive ml-1m.zip -DestinationPath data/raw/

## Exécution (depuis la racine du projet)

    python src/data/load_data.py
    python src/models/train.py
    pytest

Suivi des expériences : `mlflow ui`, puis http://127.0.0.1:5000
