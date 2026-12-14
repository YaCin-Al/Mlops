"""Entraînement du modèle baseline (moyenne par film) avec suivi MLflow."""
import json
import logging
import os
import pickle

import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def train(config: dict, models_dir: str = "models"):
    """Entraîne la baseline, l'évalue (RMSE) et sauvegarde modèle et métriques."""
    df = pd.read_csv(config["data"]["processed_path"])
    seed = config.get("model", {}).get("seed", config["data"].get("random_seed", 42))

    train_df, test_df = train_test_split(
        df, test_size=config["data"]["test_size"], random_state=seed
    )

    # Baseline : moyenne par film (sera remplacée par SVD ultérieurement)
    movie_means = train_df.groupby("movie_id")["rating_normalized"].mean()

    # Films absents du train : 0.5 par défaut
    predicted = test_df["movie_id"].map(movie_means).fillna(0.5)
    rmse = float(np.sqrt(mean_squared_error(test_df["rating_normalized"], predicted)))
    logger.info("RMSE : %.4f", rmse)

    # Artefact modèle et métriques (requis par DVC)
    os.makedirs(models_dir, exist_ok=True)
    with open(os.path.join(models_dir, "recommender.pkl"), "wb") as f:
        pickle.dump(movie_means, f)
    with open(os.path.join(models_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"rmse": rmse}, f, indent=2)

    return rmse, movie_means


if __name__ == "__main__":
    cfg = load_config()
    mlflow.set_experiment("recommender-baseline")
    with mlflow.start_run(run_name="baseline-mean"):
        mlflow.log_params(cfg.get("model", {}))
        rmse, _ = train(cfg)
        mlflow.log_metric("rmse", rmse)
        logger.info("Run MLflow enregistré !")
