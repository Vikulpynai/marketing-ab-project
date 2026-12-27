"""Автотесты модуля очистки и валидации данных (src/data.py)."""

import pandas as pd
import pytest

from src.data import clean_data, validate_data


def _make_sample_raw_df() -> pd.DataFrame:
    """Создаёт мини-таблицу, имитирующую структуру сырого marketing_AB.csv."""
    return pd.DataFrame(
        {
            "Unnamed: 0": [0, 1, 2],
            "user id": [101, 102, 103],
            "test group": [" ad ", "PSA", "ad"],
            "converted": [True, False, False],
            "total ads": [15, 5, 42],
            "most ads day": [" monday", "FRIDAY ", "Sunday"],
            "most ads hour": [10, 22, 0],
        }
    )


def test_clean_data_normalizes_columns_and_types():
    """Проверяем удаление Unnamed: 0, переименование, очистку текста и тип converted."""
    raw = _make_sample_raw_df()
    cleaned = clean_data(raw)

    assert "Unnamed: 0" not in cleaned.columns
    assert list(cleaned.columns) == [
        "user_id",
        "test_group",
        "converted",
        "total_ads",
        "most_ads_day",
        "most_ads_hour",
    ]
    assert set(cleaned["test_group"]) == {"ad", "psa"}
    assert list(cleaned["most_ads_day"]) == ["Monday", "Friday", "Sunday"]
    assert list(cleaned["converted"]) == [1, 0, 0]
    # Очищенные корректные данные должны проходить validate_data без ошибок
    validate_data(cleaned)


def test_validate_stops_on_duplicate_user_id():
    """Один пользователь не может встречаться дважды (правило честного A/B-теста)."""
    df = clean_data(_make_sample_raw_df())
    df.loc[1, "user_id"] = df.loc[0, "user_id"]

    with pytest.raises(ValueError, match="уникальность user_id"):
        validate_data(df)


def test_validate_stops_on_invalid_group():
    """Неизвестная группа эксперимента должна останавливать расчёт."""
    df = clean_data(_make_sample_raw_df())
    df.loc[0, "test_group"] = "unknown"

    with pytest.raises(ValueError, match="test_group"):
        validate_data(df)


def test_validate_stops_on_bad_hour_and_nonpositive_ads():
    """Физически невозможные значения (час 25 или 0 показов) должны вызывать ошибку."""
    df_bad_hour = clean_data(_make_sample_raw_df())
    df_bad_hour.loc[0, "most_ads_hour"] = 25
    with pytest.raises(ValueError, match="most_ads_hour"):
        validate_data(df_bad_hour)

    df_bad_ads = clean_data(_make_sample_raw_df())
    df_bad_ads.loc[0, "total_ads"] = 0
    with pytest.raises(ValueError, match="total_ads"):
        validate_data(df_bad_ads)


def test_validate_stops_on_missing_values():
    """Появление пропусков после очистки должно останавливать расчёт."""
    df = clean_data(_make_sample_raw_df())
    df.loc[0, "most_ads_day"] = None

    with pytest.raises(ValueError, match="пропуски"):
        validate_data(df)
