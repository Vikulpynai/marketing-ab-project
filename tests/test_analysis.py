"""Автотесты статистических критериев и класса ExperimentDesign (src/analysis.py)."""

import numpy as np

from src.analysis import (
    ExperimentDesign,
    bootstrap_proportion_diff_ci,
    delta_method_test,
    ztest_proportions_with_ci,
)


def test_sample_size_inverse_square_law():
    """Уменьшение MDE вдвое должно увеличивать необходимую выборку примерно в 4 раза."""
    design = ExperimentDesign(alpha=0.05, power=0.80, seed=42)
    n_large_mde = design.n_proportion(p=0.02, mde_rel=0.10)
    n_small_mde = design.n_proportion(p=0.02, mde_rel=0.05)
    ratio = n_small_mde / n_large_mde
    assert 3.8 < ratio < 4.2


def test_duration_days_includes_lag():
    """Длительность теста складывается из набора выборки на обе группы и лага метрики."""
    assert ExperimentDesign.duration_days(n_per_group=10_000, daily_users=5_000, lag_days=7) == 11


def test_aa_simulation_controls_type1_error():
    """На исторических данных без эффекта доля ложных срабатываний близка к alpha = 0.05."""
    rng = np.random.default_rng(0)
    history = rng.binomial(1, 0.05, size=10_000)
    design = ExperimentDesign(alpha=0.05, power=0.80, seed=0)
    fpr = design.simulate_conversion(history, uplift=0.0, n=1_000, n_iter=300)
    assert 0.02 <= fpr <= 0.09


def test_ab_simulation_detects_real_uplift():
    """При подмешивании заметного эффекта мощность должна быть существенно выше alpha."""
    rng = np.random.default_rng(1)
    history = rng.binomial(1, 0.05, size=10_000)
    design = ExperimentDesign(alpha=0.05, power=0.80, seed=1)
    power = design.simulate_conversion(history, uplift=0.40, n=2_000, n_iter=200)
    assert power > 0.70


def test_ztest_and_bootstrap_agree_on_significant_effect():
    """z-тест и бутстреп должны обнаруживать явную разницу долей (0 вне 95% ДИ)."""
    res = ztest_proportions_with_ci(success_a=200, n_a=10_000, success_b=300, n_b=10_000)
    boot_low, boot_high = bootstrap_proportion_diff_ci(
        success_a=200, n_a=10_000, success_b=300, n_b=10_000, n_iter=500, seed=42
    )
    assert res["assumptions_ok"] is True
    assert res["p_value"] < 0.001
    assert res["ci_low"] > 0
    assert boot_low > 0 and boot_high > boot_low


def test_delta_method_detects_ratio_difference():
    """Дельта-метод находит различие в ratio-метрике и даёт p=1.0 на одинаковых группах."""
    rng = np.random.default_rng(7)
    y_a = rng.integers(1, 5, size=3_000)
    y_b = rng.integers(1, 5, size=3_000)
    x_a = y_a * rng.normal(100, 20, size=3_000)
    x_b = y_b * rng.normal(110, 20, size=3_000)

    diff_res = delta_method_test(x_a, y_a, x_b, y_b)
    same_res = delta_method_test(x_a, y_a, x_a, y_a)
    assert diff_res["p_value"] < 0.001
    assert diff_res["ci_low"] > 0
    assert same_res["p_value"] == 1.0
