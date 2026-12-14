"""Ingestion et nettoyage des données MovieLens."""
import logging
from pathlib import Path

import pandas as pd
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_ratings(config: dict) -> pd.DataFrame:
    """Charge les ratings bruts MovieLens."""
    logger.info("Chargement des données...")
    df = pd.read_csv(
        config["data"]["raw_path"],
        sep="::",
        names=["user_id", "movie_id", "rating", "timestamp"],
        engine="python",
    )
    logger.info("Dataset chargé : %d ratings", len(df))
    logger.info("Users : %d", df["user_id"].nunique())
    logger.info("Films : %d", df["movie_id"].nunique())
    return df


def preprocess(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Supprime valeurs manquantes et doublons, normalise les notes, sauvegarde."""
    df = df.dropna().drop_duplicates(subset=["user_id", "movie_id"]).copy()
    df["rating_normalized"] = df["rating"] / 5.0

    output_path = Path(config["data"]["processed_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Données sauvegardées : %s", output_path)
    return df


if __name__ == "__main__":
    cfg = load_config()
    preprocess(load_ratings(cfg), cfg)
