"""Единая конфигурация проекта: пути, константы и параметры экспериментов."""

from pathlib import Path

# Корень проекта (папка marketing-ab-project, на уровень выше src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Пути к данным и артефактам
DATA_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "marketing_AB.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

# Параметры воспроизводимости
RANDOM_STATE = 42

# Параметры A/B-теста и проверки гипотез
ALPHA = 0.05          # уровень значимости (допустимая ошибка I рода)
POWER = 0.80          # целевая статистическая мощность (1 - beta)
BOOTSTRAP_ITERS = 1000
SIMULATION_ITERS = 1000

# Параметры ML-моделирования
TEST_SIZE = 0.20      # 20% данных в отложенный тест (используется один раз)
CV_FOLDS = 5          # 5-кратная стратифицированная кросс-валидация
TOP_K_FRACTION = 0.20 # бизнес-бюджет: отбираем топ-20% пользователей

# Ожидаемые значения столбцов для автоматических проверок качества данных
VALID_GROUPS = {"ad", "psa"}
VALID_DAYS = {
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
}
