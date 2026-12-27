"""Загрузка, аудит, очистка и автоматическая валидация данных Marketing A/B Testing."""

from pathlib import Path
import numpy as np
import pandas as pd

from src.config import DATA_RAW_PATH, VALID_DAYS, VALID_GROUPS


def load_raw_data(path: Path = DATA_RAW_PATH) -> pd.DataFrame:
    """Загружает исходный CSV без изменений."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Файл данных не найден: {path}. "
            "Скачайте marketing_AB.csv с Kaggle и положите в data/raw/."
        )
    return pd.read_csv(path)


def audit_raw_data(df: pd.DataFrame) -> dict:
    """Проводит первичный аудит сырых данных и возвращает словарь с числом проблем."""
    # Считаем границы выбросов для total ads тремя способами (для отчёта и обоснования)
    ads_col = "total ads" if "total ads" in df.columns else "total_ads"
    ads = df[ads_col]
    q1, q3 = ads.quantile(0.25), ads.quantile(0.75)
    iqr_upper = q3 + 1.5 * (q3 - q1)
    p99 = ads.quantile(0.99)
    sigma3_upper = ads.mean() + 3 * ads.std()

    id_col = "user id" if "user id" in df.columns else "user_id"

    report = {
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "has_unnamed_index": "Unnamed: 0" in df.columns,
        "missing_per_col": {col: int(v) for col, v in df.isna().sum().items()},
        "full_duplicates": int(df.duplicated().sum()),
        "user_id_duplicates": int(df.duplicated(subset=[id_col]).sum()),
        "group_counts": df.iloc[:, 2].value_counts(dropna=False).to_dict()
        if "test group" in df.columns
        else {},
        "day_values": sorted(df["most ads day"].dropna().unique().tolist())
        if "most ads day" in df.columns
        else [],
        "hour_min": int(df["most ads hour"].min()) if "most ads hour" in df.columns else None,
        "hour_max": int(df["most ads hour"].max()) if "most ads hour" in df.columns else None,
        "ads_min": float(ads.min()),
        "ads_median": float(ads.median()),
        "ads_mean": float(ads.mean()),
        "ads_p99": float(p99),
        "ads_max": float(ads.max()),
        "ads_iqr_upper": float(iqr_upper),
        "ads_outliers_iqr": int((ads > iqr_upper).sum()),
        "ads_outliers_p99": int((ads > p99).sum()),
        "ads_outliers_3sigma": int((ads > sigma3_upper).sum()),
    }
    return report


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Очищает сырой DataFrame (операции без утечки данных — без вычисления статистик)."""
    cleaned = df.copy()

    # 1. Удаляем технический столбец индекса CSV, если он присутствует
    if "Unnamed: 0" in cleaned.columns:
        cleaned = cleaned.drop(columns=["Unnamed: 0"])

    # 2. Приводим имена столбцов к snake_case (убираем пробелы для удобства в коде)
    cleaned.columns = [col.strip().lower().replace(" ", "_") for col in cleaned.columns]

    # 3. Нормализуем текстовые категории: убираем лишние пробелы и приводим регистр
    cleaned["test_group"] = cleaned["test_group"].astype(str).str.strip().str.lower()
    cleaned["most_ads_day"] = cleaned["most_ads_day"].astype(str).str.strip().str.title()

    # 4. Переводим булеву целевую переменную converted (True/False) в целые 1/0
    # Это удобно для расчёта конверсии (.mean()), статистических тестов и ML-моделей
    if cleaned["converted"].dtype == bool:
        cleaned["converted"] = cleaned["converted"].astype(int)
    else:
        cleaned["converted"] = (
            cleaned["converted"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({"true": 1, "false": 0, "1": 1, "0": 0})
        )

    # 5. Удаляем полные дубликаты и повторные записи одного пользователя (если есть)
    cleaned = cleaned.drop_duplicates()
    cleaned = cleaned.drop_duplicates(subset=["user_id"], keep="first")

    # 6. Приводим числовые столбцы к явным целочисленным типам
    cleaned["user_id"] = cleaned["user_id"].astype("int64")
    cleaned["total_ads"] = cleaned["total_ads"].astype("int64")
    cleaned["most_ads_hour"] = cleaned["most_ads_hour"].astype("int64")
    cleaned["converted"] = cleaned["converted"].astype("int64")

    return cleaned.reset_index(drop=True)


def validate_data(df: pd.DataFrame) -> None:
    """Автоматические проверки качества данных. Останавливают расчёт при нарушении."""
    expected_cols = {
        "user_id",
        "test_group",
        "converted",
        "total_ads",
        "most_ads_day",
        "most_ads_hour",
    }
    missing_cols = expected_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Отсутствуют обязательные столбцы: {missing_cols}")

    if len(df) == 0:
        raise ValueError("Набор данных пуст после очистки.")

    # Проверка отсутствия пропусков
    total_nulls = int(df.isna().sum().sum())
    if total_nulls > 0:
        raise ValueError(f"Обнаружены пропуски в очищенных данных: {total_nulls}")

    # Один пользователь = одно наблюдение (важное правило честного A/B-теста)
    if not df["user_id"].is_unique:
        dup_cnt = int(df["user_id"].duplicated().sum())
        raise ValueError(f"Нарушена уникальность user_id: найдено {dup_cnt} дубликатов.")

    # Проверка допустимых значений категорий и целевой переменной
    bad_groups = set(df["test_group"].unique()) - VALID_GROUPS
    if bad_groups:
        raise ValueError(f"Недопустимые значения в test_group: {bad_groups}")

    bad_days = set(df["most_ads_day"].unique()) - VALID_DAYS
    if bad_days:
        raise ValueError(f"Недопустимые значения в most_ads_day: {bad_days}")

    bad_targets = set(df["converted"].unique()) - {0, 1}
    if bad_targets:
        raise ValueError(f"Недопустимые значения в converted: {bad_targets}")

    # Проверка физического смысла числовых признаков
    if (df["total_ads"] <= 0).any():
        raise ValueError("Обнаружены неположительные значения total_ads (<= 0).")

    if not df["most_ads_hour"].between(0, 23).all():
        raise ValueError("Значения most_ads_hour выходят за пределы [0, 23].")


def load_clean_data(path: Path = DATA_RAW_PATH) -> pd.DataFrame:
    """Полный пайплайн: загрузить -> очистить -> провалидировать."""
    raw_df = load_raw_data(path)
    clean_df = clean_data(raw_df)
    validate_data(clean_df)
    return clean_df


if __name__ == "__main__":
    raw = load_raw_data()
    audit = audit_raw_data(raw)
    print("=== АУДИТ СЫРЫХ ДАННЫХ ===")
    for k, v in audit.items():
        print(f"{k}: {v}")

    cleaned = clean_data(raw)
    validate_data(cleaned)
    print("\n=== ПОСЛЕ ОЧИСТКИ И ВАЛИДАЦИИ ===")
    print(f"Форма таблицы: {cleaned.shape}")
    print("Типы столбцов:\n", cleaned.dtypes)
    print("\nРаспределение групп (число и доля):")
    print(cleaned["test_group"].value_counts())
    print((cleaned["test_group"].value_counts(normalize=True) * 100).round(2))
    print("\nКонверсия по группам:")
    print(cleaned.groupby("test_group")["converted"].agg(["count", "sum", "mean"]))
