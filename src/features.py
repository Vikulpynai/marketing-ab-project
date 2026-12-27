"""Генерация признаков и сборка предобработки Pipeline без утечки данных."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 4 исходных признака, которые поступают на вход Pipeline
RAW_FEATURE_COLS = ["test_group", "total_ads", "most_ads_day", "most_ads_hour"]

# Числовые признаки после FeatureBuilder
ENGINEERED_NUM_COLS = [
    "total_ads",
    "log_total_ads",
    "most_ads_hour",
    "hour_sin",
    "hour_cos",
    "is_weekend",
    "is_ad",
    "ad_x_log_ads",
]

# Категориальные признаки после FeatureBuilder
ENGINEERED_CAT_COLS = ["test_group", "most_ads_day"]


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Построчная генерация признаков (без обучения статистик -> нулевая утечка).

    Что создаём:
    - log_total_ads: сжимает длинный правый хвост показов (помогает линейной модели);
    - is_weekend: бинарный флаг выходного дня (суббота/воскресенье);
    - hour_sin / hour_cos: циклическое кодирование часа (чтобы 23:00 и 00:00 были рядом);
    - is_ad и ad_x_log_ads: взаимодействие группы и объёма показов (учитывает
      обнаруженный на EDA рост эффекта рекламы при увеличении числа показов).
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X[RAW_FEATURE_COLS].copy()
        out["log_total_ads"] = np.log1p(out["total_ads"].astype(float))
        out["is_weekend"] = out["most_ads_day"].isin(["Saturday", "Sunday"]).astype(int)
        angle = 2.0 * np.pi * out["most_ads_hour"].astype(float) / 24.0
        out["hour_sin"] = np.sin(angle)
        out["hour_cos"] = np.cos(angle)
        out["is_ad"] = (out["test_group"] == "ad").astype(int)
        out["ad_x_log_ads"] = out["is_ad"] * out["log_total_ads"]
        return out


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Собирает ColumnTransformer: импутация + масштабирование (если нужно) + OneHot."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), ENGINEERED_NUM_COLS),
            ("cat", Pipeline(cat_steps), ENGINEERED_CAT_COLS),
        ]
    )


def build_model_pipeline(estimator, scale_numeric: bool = True) -> Pipeline:
    """Единый Pipeline: генерация признаков -> обучаемая предобработка -> классификатор."""
    return Pipeline(
        steps=[
            ("features", FeatureBuilder()),
            ("prep", build_preprocessor(scale_numeric=scale_numeric)),
            ("clf", estimator),
        ]
    )
