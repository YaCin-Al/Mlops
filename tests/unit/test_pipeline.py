import pandas as pd

from src.data.load_data import preprocess
from src.models.train import train


def make_config(tmp_path):
    return {
        "data": {"processed_path": str(tmp_path / "clean.csv"), "test_size": 0.2},
        "model": {"seed": 42},
    }


def make_ratings():
    return pd.DataFrame(
        {
            "user_id": [u for u in range(1, 6) for _ in range(4)],
            "movie_id": [1, 2, 3, 4] * 5,
            "rating": [1, 2, 4, 5] * 5,
            "timestamp": range(20),
        }
    )


def test_preprocess_removes_duplicates_and_normalizes(tmp_path):
    df = pd.concat([make_ratings(), make_ratings().head(3)])
    out = preprocess(df, make_config(tmp_path))
    assert len(out) == 20
    assert out["rating_normalized"].between(0, 1).all()


def test_train_saves_artifacts(tmp_path):
    config = make_config(tmp_path)
    preprocess(make_ratings(), config)
    rmse, _ = train(config, models_dir=str(tmp_path))
    assert 0 <= rmse <= 1
    assert (tmp_path / "recommender.pkl").exists()
    assert (tmp_path / "metrics.json").exists()
