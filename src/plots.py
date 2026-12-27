"""Построение и сохранение графиков EDA, срезов и дизайна A/B-теста в reports/figures/."""

import matplotlib
matplotlib.use("Agg")  # сохраняем PNG без всплывающих окон

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis import (
    DAY_ORDER,
    add_analysis_segments,
    compute_slice_table,
    run_design_study,
    ztest_proportions_with_ci,
)
from src.config import FIGURES_DIR
from src.data import load_clean_data


def _setup_style() -> None:
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


def plot_ads_distribution(df: pd.DataFrame) -> None:
    """График 1: Распределение числа показов (сырое и после log1p)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    p99 = df["total_ads"].quantile(0.99)
    med = df["total_ads"].median()
    mean = df["total_ads"].mean()

    axes[0].hist(df["total_ads"].clip(upper=300), bins=50, color="#4C78A8", edgecolor="white")
    axes[0].axvline(med, color="#E45756", linestyle="--", label=f"Медиана = {med:.0f}")
    axes[0].axvline(mean, color="#F58518", linestyle="-", label=f"Среднее = {mean:.1f}")
    axes[0].axvline(p99, color="#54A24B", linestyle=":", label=f"99-й перцентиль = {p99:.0f}")
    axes[0].set_title("Распределение total_ads (обрезано на 300 для наглядности)")
    axes[0].set_xlabel("Число показов на пользователя")
    axes[0].set_ylabel("Число пользователей")
    axes[0].legend(fontsize=8)

    axes[1].hist(np.log1p(df["total_ads"]), bins=45, color="#72B7B2", edgecolor="white")
    axes[1].set_title("Распределение log(1 + total_ads)")
    axes[1].set_xlabel("log(1 + число показов)")
    axes[1].set_ylabel("Число пользователей")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_total_ads_distribution.png")
    plt.close()


def plot_overall_ab(df: pd.DataFrame) -> None:
    """График 2: Конверсия в группах ad и psa с 95% доверительными интервалами."""
    ad = df[df["test_group"] == "ad"]["converted"]
    psa = df[df["test_group"] == "psa"]["converted"]
    res = ztest_proportions_with_ci(int(psa.sum()), len(psa), int(ad.sum()), len(ad))

    groups = [f"psa (контроль)\nn = {len(psa):,}", f"ad (реклама)\nn = {len(ad):,}"]
    rates = [psa.mean() * 100, ad.mean() * 100]
    errors = [
        1.96 * np.sqrt(psa.mean() * (1 - psa.mean()) / len(psa)) * 100,
        1.96 * np.sqrt(ad.mean() * (1 - ad.mean()) / len(ad)) * 100,
    ]

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bars = ax.bar(groups, rates, yerr=errors, capsize=6, color=["#9D9D9D", "#4C78A8"], width=0.5)
    for bar, rate in zip(bars, rates):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            rate + 0.14,
            f"{rate:.3f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    ax.set_ylim(0, max(rates) * 1.28)
    ax.set_ylabel("Конверсия в покупку, %")
    ax.set_title(
        f"Основной A/B-тест: +{res['diff'] * 100:.3f} п.п. "
        f"(lift +{res['rel_lift'] * 100:.1f}%, p = {res['p_value']:.2e})"
    )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_conversion_by_group.png")
    plt.close()


def plot_ads_bucket_slice(df_seg: pd.DataFrame) -> None:
    """График 3: Срез по сегментам показов (проверка парадокса Симпсона)."""
    sl = compute_slice_table(df_seg, "ads_bucket")
    x = np.arange(len(sl))
    width = 0.38

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    b1 = ax.bar(x - width / 2, sl["conv_psa_pct"], width, label="psa (контроль)", color="#9D9D9D")
    b2 = ax.bar(x + width / 2, sl["conv_ad_pct"], width, label="ad (реклама)", color="#4C78A8")

    for i, row in sl.iterrows():
        top = max(row["conv_ad_pct"], row["conv_psa_pct"])
        color = "#2CA02C" if row["diff_pp"] > 0 else "#D62728"
        ax.text(
            i,
            top + 0.55,
            f"{row['diff_pp']:+.2f} п.п.",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color=color,
        )

    labels = [
        f"{row['ads_bucket']}\n(ad:{row['n_ad']:,}\npsa:{row['n_psa']:,})"
        for _, row in sl.iterrows()
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, sl["conv_ad_pct"].max() * 1.2)
    ax.set_ylabel("Конверсия, %")
    ax.set_xlabel("Сегмент по числу показов (total_ads)")
    ax.set_title("Срез по числу показов: эффект рекламы проявляется от 26+ показов")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_slice_ads_bucket_simpson.png")
    plt.close()


def plot_day_and_time_slices(df_seg: pd.DataFrame) -> None:
    """График 4: Срезы по дням недели и времени суток (ad vs psa)."""
    sl_day = compute_slice_table(df_seg, "most_ads_day", order=DAY_ORDER)
    sl_time = compute_slice_table(df_seg, "time_of_day")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    # Дни недели
    x1 = np.arange(len(sl_day))
    axes[0].plot(x1, sl_day["conv_ad_pct"], "o-", color="#4C78A8", lw=2, label="ad (реклама)")
    axes[0].plot(x1, sl_day["conv_psa_pct"], "s--", color="#9D9D9D", lw=2, label="psa (контроль)")
    axes[0].set_xticks(x1)
    axes[0].set_xticklabels(["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"])
    axes[0].set_ylabel("Конверсия, %")
    axes[0].set_title("Срез по дням недели (ad > psa во все 7 дней)")
    axes[0].legend()

    # Время суток
    x2 = np.arange(len(sl_time))
    w = 0.36
    axes[1].bar(x2 - w / 2, sl_time["conv_psa_pct"], w, color="#9D9D9D", label="psa (контроль)")
    axes[1].bar(x2 + w / 2, sl_time["conv_ad_pct"], w, color="#4C78A8", label="ad (реклама)")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(sl_time["time_of_day"], fontsize=8.5)
    axes[1].set_ylabel("Конверсия, %")
    axes[1].set_title("Срез по времени суток (пик: День и Вечер)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_slice_day_and_hour.png")
    plt.close()


def plot_ab_design(design_res: dict) -> None:
    """График 5: Дизайн A/B-теста — зависимость выборки от MDE и мощность симуляции."""
    mde_df = pd.DataFrame(design_res["mde_table"])
    pow_df = pd.DataFrame(design_res["ab_power_table"])

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    axes[0].plot(mde_df["mde_rel_pct"], mde_df["n_per_group"], "o-", color="#4C78A8", lw=2)
    axes[0].set_yscale("log")
    for _, r in mde_df.iterrows():
        axes[0].annotate(
            f"{r['n_per_group']:,}",
            (r["mde_rel_pct"], r["n_per_group"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
        )
    axes[0].set_xlabel("Относительный MDE, %")
    axes[0].set_ylabel("Размер одной группы n (лог. шкала)")
    axes[0].set_title("Размер выборки падает квадратично с ростом MDE")

    x = np.arange(len(pow_df))
    w = 0.35
    axes[1].bar(x - w / 2, pow_df["sim_power"], w, color="#4C78A8", label="А/В-симуляция")
    axes[1].bar(x + w / 2, pow_df["analytic_power"], w, color="#F58518", label="Формула (NormalIndPower)")
    axes[1].axhline(0.80, color="#E45756", linestyle="--", label="Целевая мощность 80%")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"+{u}%" for u in pow_df["uplift_pct"]])
    axes[1].set_ylim(0, 1.0)
    axes[1].set_ylabel("Мощность (1 - beta)")
    axes[1].set_xlabel("Подмешанный относительный эффект (n = 5 000)")
    axes[1].set_title(f"Калибровка мощности (А/А FPR = {design_res['aa_false_positive_rate']:.3f})")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_mde_and_power_curve.png")
    plt.close()


def generate_all_eda_plots() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    _setup_style()
    df = load_clean_data()
    df_seg = add_analysis_segments(df)
    design_res = run_design_study(df)

    plot_ads_distribution(df)
    plot_overall_ab(df)
    plot_ads_bucket_slice(df_seg)
    plot_day_and_time_slices(df_seg)
    plot_ab_design(design_res)
    print(f"Все 5 графиков сохранены в: {FIGURES_DIR}")


if __name__ == "__main__":
    generate_all_eda_plots()
