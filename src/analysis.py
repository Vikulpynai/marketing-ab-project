"""Сегментный анализ, проверка гипотез, бутстреп, дельта-метод и дизайн A/B-теста."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize, proportions_ztest

from src.config import ALPHA, BOOTSTRAP_ITERS, POWER, PROJECT_ROOT, RANDOM_STATE, REPORTS_DIR
from src.data import load_clean_data

DAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


def add_analysis_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет понятные бизнес-сегменты для срезов и проверки парадокса Симпсона."""
    out = df.copy()

    # 1. Сегменты по объёму показов (замена временных когорт, т.к. дат в наборе нет)
    out["ads_bucket"] = pd.cut(
        out["total_ads"],
        bins=[0, 10, 25, 50, 100, np.inf],
        labels=["1-10", "11-25", "26-50", "51-100", "100+"],
    )

    # 2. Время суток пика показов
    out["time_of_day"] = pd.cut(
        out["most_ads_hour"],
        bins=[-1, 5, 11, 17, 23],
        labels=["Ночь (0-5)", "Утро (6-11)", "День (12-17)", "Вечер (18-23)"],
    )

    # 3. Будни vs выходные
    out["day_type"] = np.where(
        out["most_ads_day"].isin(["Saturday", "Sunday"]),
        "Выходные",
        "Будни",
    )
    return out


def compute_slice_table(df: pd.DataFrame, slice_col: str, order: list | None = None) -> pd.DataFrame:
    """Строит срез: размеры групп n, конверсии ad и psa, разницу в п.п. и относительный lift."""
    grouped = (
        df.groupby([slice_col, "test_group"], observed=False)["converted"]
        .agg(n="count", conv_sum="sum", conv_rate="mean")
        .unstack("test_group")
    )

    table = pd.DataFrame(index=grouped.index)
    table["n_ad"] = grouped["n"]["ad"].astype(int)
    table["n_psa"] = grouped["n"]["psa"].astype(int)
    table["conv_ad_pct"] = (grouped["conv_rate"]["ad"] * 100).round(3)
    table["conv_psa_pct"] = (grouped["conv_rate"]["psa"] * 100).round(3)
    table["diff_pp"] = (table["conv_ad_pct"] - table["conv_psa_pct"]).round(3)
    table["rel_lift_pct"] = (
        (grouped["conv_rate"]["ad"] - grouped["conv_rate"]["psa"])
        / grouped["conv_rate"]["psa"]
        * 100
    ).round(1)
    table["ad_higher"] = table["diff_pp"] > 0

    if order is not None:
        table = table.reindex(order)

    return table.reset_index()


def ztest_proportions_with_ci(
    success_a: int,
    n_a: int,
    success_b: int,
    n_b: int,
    alpha: float = ALPHA,
) -> dict:
    """Двусторонний z-тест для двух долей (B - A) с проверкой условий и 95% ДИ Уолда."""
    p_a = success_a / n_a
    p_b = success_b / n_b

    # Условие применимости нормальной аппроксимации: >= 5 успехов и >= 5 неуспехов в обеих группах
    min_expected = min(success_a, n_a - success_a, success_b, n_b - success_b)
    assumptions_ok = bool(min_expected >= 5)

    z_stat, p_val = proportions_ztest([success_b, success_a], [n_b, n_a], alternative="two-sided")
    diff = p_b - p_a
    se = float(np.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b))
    z_crit = float(stats.norm.ppf(1 - alpha / 2))

    return {
        "n_a": int(n_a),
        "n_b": int(n_b),
        "rate_a": float(p_a),
        "rate_b": float(p_b),
        "diff": float(diff),
        "rel_lift": float(diff / p_a) if p_a > 0 else np.nan,
        "ci_low": float(diff - z_crit * se),
        "ci_high": float(diff + z_crit * se),
        "z_stat": float(z_stat),
        "p_value": float(p_val),
        "assumptions_ok": assumptions_ok,
        "min_cell_count": int(min_expected),
    }


def bootstrap_proportion_diff_ci(
    success_a: int,
    n_a: int,
    success_b: int,
    n_b: int,
    n_iter: int = BOOTSTRAP_ITERS,
    alpha: float = ALPHA,
    seed: int = RANDOM_STATE,
) -> tuple[float, float]:
    """95% бутстреп-ДИ для разницы долей (p_b - p_a).

    Для бинарной метрики (0/1) выборка n объектов с возвращением эквивалентна
    биномиальному распределению Binomial(n, p), что даёт точный бутстреп без потерь скорости.
    """
    rng = np.random.default_rng(seed)
    p_a = success_a / n_a
    p_b = success_b / n_b
    boot_a = rng.binomial(n_a, p_a, size=n_iter) / n_a
    boot_b = rng.binomial(n_b, p_b, size=n_iter) / n_b
    diffs = boot_b - boot_a
    low, high = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(low), float(high)


def delta_method_test(
    x_a: np.ndarray,
    y_a: np.ndarray,
    x_b: np.ndarray,
    y_b: np.ndarray,
    alpha: float = ALPHA,
) -> dict:
    """Дельта-метод для разницы ratio-метрик R = sum(x) / sum(y) по пользователям (B - A)."""
    def _ratio_and_var(x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        mx, my = x.mean(), y.mean()
        r = mx / my
        cov = np.cov(x, y, ddof=1)[0, 1]
        num = x.var(ddof=1) - 2 * r * cov + (r ** 2) * y.var(ddof=1)
        var = num / ((my ** 2) * len(x))
        return float(r), float(var)

    ra, va = _ratio_and_var(x_a, y_a)
    rb, vb = _ratio_and_var(x_b, y_b)
    diff = rb - ra
    se = float(np.sqrt(va + vb))
    z_stat = diff / se if se > 0 else 0.0
    p_val = float(2 * stats.norm.sf(abs(z_stat)))
    z_crit = float(stats.norm.ppf(1 - alpha / 2))

    return {
        "ratio_a": ra,
        "ratio_b": rb,
        "diff": diff,
        "ci_low": float(diff - z_crit * se),
        "ci_high": float(diff + z_crit * se),
        "z_stat": float(z_stat),
        "p_value": p_val,
    }


def welch_mean_diff_with_ci(
    a: np.ndarray,
    b: np.ndarray,
    alpha: float = ALPHA,
) -> dict:
    """t-тест Уэлча для разницы средних (B - A) с 95% ДИ + контрольный критерий Манна-Уитни."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    t_res = stats.ttest_ind(b, a, equal_var=False)
    u_res = stats.mannwhitneyu(b, a, alternative="two-sided")

    diff = float(b.mean() - a.mean())
    se = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
    z_crit = float(stats.norm.ppf(1 - alpha / 2))

    return {
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "median_a": float(np.median(a)),
        "median_b": float(np.median(b)),
        "diff": diff,
        "ci_low": float(diff - z_crit * se),
        "ci_high": float(diff + z_crit * se),
        "t_stat": float(t_res.statistic),
        "p_value": float(t_res.pvalue),
        "mannwhitney_p": float(u_res.pvalue),
    }


class ExperimentDesign:
    """Дизайн A/B-эксперимента до запуска: MDE, длительность, А/А и А/В симуляции."""

    def __init__(self, alpha: float = ALPHA, power: float = POWER, seed: int = RANDOM_STATE):
        self.alpha = alpha
        self.power = power
        self.rng = np.random.default_rng(seed)

    def n_proportion(self, p: float, mde_rel: float) -> int:
        """Необходимый размер одной группы (при равном сплите 50/50) для заданного относительного MDE."""
        es = proportion_effectsize(p * (1 + mde_rel), p)
        n = NormalIndPower().solve_power(abs(es), alpha=self.alpha, power=self.power)
        return int(np.ceil(n))

    @staticmethod
    def duration_days(n_per_group: int, daily_users: int, groups: int = 2, lag_days: int = 0) -> int:
        """Длительность теста в днях: набор выборки + лаг созревания метрики."""
        return int(np.ceil(n_per_group * groups / daily_users)) + lag_days

    def simulate_conversion(
        self,
        values: np.ndarray,
        uplift: float = 0.0,
        n: int = 5000,
        n_iter: int = 500,
    ) -> float:
        """Симуляция z-теста на исторической конверсии.

        uplift == 0 -> А/А-тест (оценка ошибки I рода, ожидаем ~ alpha = 0.05).
        uplift > 0  -> А/В-тест (оценка мощности): каждый '0' в группе B с вероятностью q
                       превращается в '1', чтобы конверсия выросла ровно на uplift относительно.
        """
        arr = np.asarray(values, dtype=int)
        p0 = arr.mean()
        q = (p0 * uplift) / (1 - p0) if uplift > 0 else 0.0

        hits = 0
        for _ in range(n_iter):
            a = self.rng.choice(arr, size=n, replace=True)
            b = self.rng.choice(arr, size=n, replace=True)
            if uplift > 0:
                flips = (b == 0) & (self.rng.random(n) < q)
                b = np.where(flips, 1, b)
            _, pval = proportions_ztest([b.sum(), a.sum()], [n, n])
            hits += int(pval < self.alpha)

        return hits / n_iter


def run_all_hypotheses(df: pd.DataFrame) -> pd.DataFrame:
    """Проверяет 4 заранее сформулированные гипотезы и применяет поправку Холма."""
    df_seg = add_analysis_segments(df)
    ad = df_seg[df_seg["test_group"] == "ad"]
    psa = df_seg[df_seg["test_group"] == "psa"]

    # H1: Основная гипотеза (конверсия ad vs psa)
    h1 = ztest_proportions_with_ci(
        int(psa["converted"].sum()),
        len(psa),
        int(ad["converted"].sum()),
        len(ad),
    )
    boot_low, boot_high = bootstrap_proportion_diff_ci(
        int(psa["converted"].sum()),
        len(psa),
        int(ad["converted"].sum()),
        len(ad),
    )

    # H2: Ratio-метрика (покупок на 1 000 показов, дельта-метод)
    h2 = delta_method_test(
        psa["converted"].values * 1000.0,
        psa["total_ads"].values,
        ad["converted"].values * 1000.0,
        ad["total_ads"].values,
    )

    # H3: Баланс ковариат (среднее число показов total_ads: ad vs psa)
    h3 = welch_mean_diff_with_ci(psa["total_ads"].values, ad["total_ads"].values)

    # H4: Наблюдательная гипотеза (будни vs выходные внутри группы ad)
    wknd = ad[ad["day_type"] == "Выходные"]
    wkdy = ad[ad["day_type"] == "Будни"]
    h4 = ztest_proportions_with_ci(
        int(wknd["converted"].sum()),
        len(wknd),
        int(wkdy["converted"].sum()),
        len(wkdy),
    )

    rows = [
        {
            "id": "H1",
            "hypothesis": "Конверсия: ad vs psa (основная)",
            "criterion": "z-тест долей + бутстреп",
            "group_a": f"{h1['rate_a'] * 100:.3f}% (n={h1['n_a']})",
            "group_b": f"{h1['rate_b'] * 100:.3f}% (n={h1['n_b']})",
            "effect": f"{h1['diff'] * 100:+.3f} п.п. (lift {h1['rel_lift'] * 100:+.1f}%)",
            "ci_95": f"[{h1['ci_low'] * 100:+.3f}; {h1['ci_high'] * 100:+.3f}] п.п. (boot: [{boot_low * 100:+.3f}; {boot_high * 100:+.3f}])",
            "p_raw": h1["p_value"],
            "causal_note": "Рандомизированный A/B-тест (учёт баланса в H3)",
        },
        {
            "id": "H2",
            "hypothesis": "Покупок на 1000 показов (ratio): ad vs psa",
            "criterion": "Дельта-метод",
            "group_a": f"{h2['ratio_a']:.3f} / 1000",
            "group_b": f"{h2['ratio_b']:.3f} / 1000",
            "effect": f"{h2['diff']:+.3f} / 1000",
            "ci_95": f"[{h2['ci_low']:+.3f}; {h2['ci_high']:+.3f}]",
            "p_raw": h2["p_value"],
            "causal_note": "Ratio-метрика на уровне пользователей",
        },
        {
            "id": "H3",
            "hypothesis": "Баланс ковариаты total_ads: ad vs psa",
            "criterion": "t-тест Уэлча (+ Манн-Уитни)",
            "group_a": f"mean={h3['mean_a']:.2f}, med={h3['median_a']:.0f}",
            "group_b": f"mean={h3['mean_b']:.2f}, med={h3['median_b']:.0f}",
            "effect": f"{h3['diff']:+.2f} показов",
            "ci_95": f"[{h3['ci_low']:+.2f}; {h3['ci_high']:+.2f}] (MW p={h3['mannwhitney_p']:.3g})",
            "p_raw": h3["p_value"],
            "causal_note": "Проверка качества рандомизации",
        },
        {
            "id": "H4",
            "hypothesis": "Конверсия в группе ad: Будни vs Выходные",
            "criterion": "z-тест долей",
            "group_a": f"{h4['rate_a'] * 100:.3f}% (n={h4['n_a']})",
            "group_b": f"{h4['rate_b'] * 100:.3f}% (n={h4['n_b']})",
            "effect": f"{h4['diff'] * 100:+.3f} п.п.",
            "ci_95": f"[{h4['ci_low'] * 100:+.3f}; {h4['ci_high'] * 100:+.3f}] п.п.",
            "p_raw": h4["p_value"],
            "causal_note": "Наблюдательная связь (НЕ причина)",
        },
    ]

    res = pd.DataFrame(rows)
    reject, p_holm, _, _ = multipletests(res["p_raw"], alpha=ALPHA, method="holm")
    res["p_holm"] = p_holm
    res["significant_holm"] = reject
    return res


def run_sensitivity_without_p99(df: pd.DataFrame) -> dict:
    """Проверка устойчивости основного эффекта при отсечении топ-1% по total_ads."""
    p99 = df["total_ads"].quantile(0.99)
    sub = df[df["total_ads"] <= p99]
    ad = sub[sub["test_group"] == "ad"]
    psa = sub[sub["test_group"] == "psa"]
    res = ztest_proportions_with_ci(
        int(psa["converted"].sum()), len(psa), int(ad["converted"].sum()), len(ad)
    )
    res["p99_threshold"] = float(p99)
    res["rows_kept"] = int(len(sub))
    return res


def run_design_study(df: pd.DataFrame, config_path: Path | None = None) -> dict:
    """Выполняет расчёт MDE/длительности, А/А и А/В симуляции по конфигу ab_design.yaml."""
    cfg_path = config_path or (PROJECT_ROOT / "configs" / "ab_design.yaml")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    psa_conv = df.loc[df["test_group"] == "psa", "converted"].values
    p0 = float(psa_conv.mean())
    design = ExperimentDesign(alpha=cfg["alpha"], power=cfg["power"], seed=cfg["seed"])

    # 1. Таблица размера выборки и длительности по сетке MDE
    mde_rows = []
    for mde in cfg["mde_grid"]:
        n_grp = design.n_proportion(p0, mde)
        days = design.duration_days(n_grp, cfg["daily_users"])
        mde_rows.append(
            {
                "mde_rel_pct": int(mde * 100),
                "n_per_group": n_grp,
                "days_at_daily_users": days,
                "fits_4_weeks": bool(days <= 28),
            }
        )

    # 2. А/А-симуляция (проверка контроля ошибки I рода)
    aa_fpr = design.simulate_conversion(
        psa_conv, uplift=0.0, n=cfg["sim_sample_size"], n_iter=cfg["sim_iters"]
    )

    # 3. А/В-симуляция мощности и сравнение с аналитической формулой
    power_rows = []
    for uplift in cfg["sim_uplifts"]:
        sim_pow = design.simulate_conversion(
            psa_conv, uplift=uplift, n=cfg["sim_sample_size"], n_iter=cfg["sim_iters"]
        )
        es = proportion_effectsize(p0 * (1 + uplift), p0)
        analytic_pow = float(
            NormalIndPower().power(abs(es), nobs1=cfg["sim_sample_size"], alpha=cfg["alpha"])
        )
        power_rows.append(
            {
                "uplift_pct": int(uplift * 100),
                "sim_power": round(sim_pow, 3),
                "analytic_power": round(analytic_pow, 3),
            }
        )

    return {
        "baseline_psa_conversion": round(p0, 5),
        "mde_table": mde_rows,
        "aa_false_positive_rate": round(aa_fpr, 4),
        "ab_power_table": power_rows,
    }


if __name__ == "__main__":
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_clean_data()
    df_seg = add_analysis_segments(df)

    print("=== 1. ГИПОТЕЗЫ С ПОПРАВКОЙ ХОЛМА ===")
    hyp_df = run_all_hypotheses(df)
    print(hyp_df[["id", "hypothesis", "effect", "ci_95", "p_raw", "p_holm", "significant_holm"]].to_string(index=False))
    hyp_df.to_csv(REPORTS_DIR / "hypotheses_summary.csv", index=False)

    print("\n=== 2. ПРОВЕРКА УСТОЙЧИВОСТИ БЕЗ ВЫБРОСОВ (total_ads <= p99) ===")
    sens = run_sensitivity_without_p99(df)
    print(
        f"Порог p99={sens['p99_threshold']:.0f}, осталось={sens['rows_kept']}, "
        f"ad={sens['rate_b']*100:.3f}%, psa={sens['rate_a']*100:.3f}%, "
        f"diff={sens['diff']*100:+.3f} п.п., p={sens['p_value']:.3e}"
    )

    print("\n=== 3. СРЕЗ ПО СЕГМЕНТАМ ПОКАЗОВ (проверка парадокса Симпсона) ===")
    s_ads = compute_slice_table(df_seg, "ads_bucket")
    print(s_ads.to_string(index=False))

    print("\n=== 4. СРЕЗ ПО ДНЯМ НЕДЕЛИ ===")
    s_days = compute_slice_table(df_seg, "most_ads_day", order=DAY_ORDER)
    print(s_days.to_string(index=False))

    print("\n=== 5. СРЕЗ ПО ВРЕМЕНИ СУТОК ===")
    s_time = compute_slice_table(df_seg, "time_of_day")
    print(s_time.to_string(index=False))

    print("\n=== 6. ДИЗАЙН A/B-ТЕСТА (MDE, А/А и А/В симуляции) ===")
    design_res = run_design_study(df)
    print("Базовая конверсия (psa):", design_res["baseline_psa_conversion"])
    print("А/А-тест (ошибка I рода, ожидаем ~0.05):", design_res["aa_false_positive_rate"])
    print("\nТаблица MDE и длительности:")
    print(pd.DataFrame(design_res["mde_table"]).to_string(index=False))
    print("\nМощность А/В-симуляции vs формула (n=5000 на группу):")
    print(pd.DataFrame(design_res["ab_power_table"]).to_string(index=False))

    # Сохраняем сводный JSON для Streamlit и отчёта
    (REPORTS_DIR / "ab_design_report.json").write_text(
        json.dumps(design_res, ensure_ascii=False, indent=2), encoding="utf-8"
    )
