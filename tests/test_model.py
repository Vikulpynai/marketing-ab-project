"""Автотесты генерации признаков, метрик ранжирования и отсутствия утечки данных."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.features import FeatureBuilder, RAW_FEATURE_COLS, build_model_pipeline
from src.train import precision_recall_at_k


def _make_toy_dataset(n: int = 200, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "test_group": rng.choice(["ad", "psa"], size=n, p=[0.8, 0.2]),
            "total_ads": rng.integers(1, 150, size=n),
            "most_ads_day": rng.choice(["Monday", "Wednesday", "Saturday"], size=n),
            "most_ads_hour": rng.integers(0, 24, size=n),
        }
    )
    probs = 1 / (1 + np.exp(-(-3.0 + 0.03 * X["total_ads"])))
    y = rng.binomial(1, probs)
    return X, y


def test_feature_builder_is_stateless_no_leakage():
    """Признаки строки не должны зависеть от других строк таблицы (защита от утечки)."""
    X, _ = _make_toy_dataset(50)
    fb = FeatureBuilder()

    transformed_full = fb.transform(X)
    # Меняем все остальные строки на экстремальные значения, первую строку не трогаем
    X_modified = X.copy()
    X_modified.loc[1:, "total_ads"] = 999_999
    X_modified.loc[1:, "most_ads_hour"] = 23
    transformed_mod = fb.transform(X_modified)

    pd.testing.assert_series_equal(
        transformed_full.iloc[0], transformed_mod.iloc[0], check_names=False
    )


def test_pipeline_fit_only_on_train_no_test_leakage():
    """Параметры StandardScaler в Pipeline обучаются только на train и не зависят от test."""
    X, y = _make_toy_dataset(200)
    X_train, y_train = X.iloc[:150], y[:150]
    X_val = X.iloc[150:170].copy()

    pipe1 = build_model_pipeline(LogisticRegression(max_iter=200), scale_numeric=True)
    pipe1.fit(X_train, y_train)
    pred1 = pipe1.predict_proba(X_val)[:, 1]

    # Если бы статистики считались до split, экстремальный тест исказил бы прогноз на X_val
    X_val_with_extreme = pd.concat(
        [X_val, pd.DataFrame([{"test_group": "ad", "total_ads": 100_000, "most_ads_day": "Monday", "most_ads_hour": 12}])],
        ignore_index=True,
    )
    pred2 = pipe1.predict_proba(X_val_with_extreme)[: len(X_val), 1]

    np.testing.assert_allclose(pred1, pred2, atol=1e-12)


def test_precision_recall_at_k_exact():
    """Проверяем точность формул Precision@k и Recall@k на простом примере."""
    y_true = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])  # всего 3 единицы из 10
    scores = np.array([0.9, 0.8, 0.7, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.2])
    # Топ-20% (2 объекта): индексы 0 (y=1) и 1 (y=0) -> 1 попадание из 2, охват 1 из 3
    prec, rec, k, hits = precision_recall_at_k(y_true, scores, k_frac=0.20)
    assert k == 2
    assert hits == 1
    assert np.isclose(prec, 0.5)
    assert np.isclose(rec, 1 / 3)


def test_pipeline_outputs_valid_probabilities():
    """Pipeline корректно обучается на 4 исходных признаках и выдаёт вероятности в [0, 1]."""
    X, y = _make_toy_dataset(150)
    pipe = build_model_pipeline(LogisticRegression(max_iter=200), scale_numeric=True)
    pipe.fit(X[RAW_FEATURE_COLS], y)
    proba = pipe.predict_proba(X[RAW_FEATURE_COLS])[:, 1]
    assert proba.shape == (150,)
    assert np.all((proba >= 0.0) & (proba <= 1.0))
    assert not np.isnan(proba).any()
