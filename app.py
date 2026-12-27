"""Интерактивное Streamlit-приложение для анализа Marketing A/B Testing и таргетинга."""

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.analysis import (
    DAY_ORDER,
    ExperimentDesign,
    add_analysis_segments,
    compute_slice_table,
    ztest_proportions_with_ci,
)
from src.config import MODELS_DIR, REPORTS_DIR
from src.data import load_clean_data

st.set_page_config(
    page_title="Marketing A/B Testing & Тарегетинг",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def get_data() -> pd.DataFrame:
    """Кэширует очищенный и размеченный по сегментам датасет (быстрая работа фильтров)."""
    return add_analysis_segments(load_clean_data())


@st.cache_resource
def get_model():
    """Загружает обученный Pipeline лучшей модели, если он уже создан через src.train."""
    model_path = MODELS_DIR / "best_model.joblib"
    if not model_path.exists():
        return None
    return joblib.load(model_path)


def load_csv_if_exists(name: str) -> pd.DataFrame | None:
    path = REPORTS_DIR / name
    return pd.read_csv(path) if path.exists() else None


def load_json_if_exists(name: str) -> dict | None:
    path = REPORTS_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


st.title("📊 Оценка эффективности рекламной кампании (Marketing A/B Testing)")
st.markdown(
    "**Бизнес-вопрос:** Повышает ли платная реклама (`ad`) конверсию в покупку по сравнению с "
    "контрольной социальной рекламой (`psa`), и каким сегментам пользователей выгоднее показывать рекламу?"
)

df = get_data()

# Боковая панель с фильтрами (элементы управления для вкладки A/B и срезов)
st.sidebar.header("Фильтры аудитории (A/B-тест)")

all_buckets = list(df["ads_bucket"].cat.categories)
selected_buckets = st.sidebar.multiselect(
    "Сегмент по числу показов (total_ads):",
    options=all_buckets,
    default=all_buckets,
)

selected_day_types = st.sidebar.multiselect(
    "Тип дня недели:",
    options=["Будни", "Выходные"],
    default=["Будни", "Выходные"],
)

all_times = list(df["time_of_day"].cat.categories)
selected_times = st.sidebar.multiselect(
    "Время суток пика показов:",
    options=all_times,
    default=all_times,
)

filtered = df[
    df["ads_bucket"].isin(selected_buckets)
    & df["day_type"].isin(selected_day_types)
    & df["time_of_day"].isin(selected_times)
]

tab1, tab2, tab3 = st.tabs(
    [
        "1. A/B-тест и срезы (Симпсон)",
        "2. Дизайн теста (MDE) и ROI-калькулятор",
        "3. ML-таргетинг и прогноз",
    ]
)

# ==================== ВКЛАДКА 1: A/B-ТЕСТ И СРЕЗЫ ====================
with tab1:
    st.subheader("Результаты A/B-теста на выбранной аудитории")

    ad_sub = filtered[filtered["test_group"] == "ad"]
    psa_sub = filtered[filtered["test_group"] == "psa"]

    if len(ad_sub) < 10 or len(psa_sub) < 10:
        st.warning("Недостаточно данных в выбранных фильтрах. Расширьте выбор сегментов слева.")
    else:
        res = ztest_proportions_with_ci(
            int(psa_sub["converted"].sum()),
            len(psa_sub),
            int(ad_sub["converted"].sum()),
            len(ad_sub),
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Конверсия ad (реклама)",
            f"{res['rate_b'] * 100:.3f}%",
            f"n = {res['n_b']:,}",
        )
        c2.metric(
            "Конверсия psa (контроль)",
            f"{res['rate_a'] * 100:.3f}%",
            f"n = {res['n_a']:,}",
        )
        c3.metric(
            "Разница (ad − psa)",
            f"{res['diff'] * 100:+.3f} п.п.",
            f"lift {res['rel_lift'] * 100:+.1f}%",
        )
        c4.metric(
            "p-value (z-тест)",
            f"{res['p_value']:.2e}" if res["p_value"] < 0.001 else f"{res['p_value']:.4f}",
            "Значимо (p < 0.05)" if res["p_value"] < 0.05 else "Не значимо",
        )

        st.info(
            f"**95% доверительный интервал разницы:** "
            f"[{res['ci_low'] * 100:+.3f}; {res['ci_high'] * 100:+.3f}] п.п. "
            f"(условие нормальной аппроксимации >= 5 в ячейках: "
            f"{'выполнено' if res['assumptions_ok'] else 'не выполнено'}, min = {res['min_cell_count']})."
        )

        st.markdown("---")
        slice_choice = st.selectbox(
            "Выберите разрез для проверки однородности эффекта (парадокс Симпсона):",
            options=[
                ("ads_bucket", "По числу показов (total_ads)"),
                ("most_ads_day", "По дням недели"),
                ("time_of_day", "По времени суток"),
            ],
            format_func=lambda x: x[1],
        )
        col_name, col_label = slice_choice
        order = DAY_ORDER if col_name == "most_ads_day" else None
        sl_df = compute_slice_table(filtered, col_name, order=order).dropna()

        col_chart, col_tbl = st.columns([1.2, 1.0])
        with col_chart:
            fig, ax = plt.subplots(figsize=(7, 4))
            x = np.arange(len(sl_df))
            w = 0.36
            ax.bar(x - w / 2, sl_df["conv_psa_pct"], w, label="psa (контроль)", color="#9D9D9D")
            ax.bar(x + w / 2, sl_df["conv_ad_pct"], w, label="ad (реклама)", color="#4C78A8")
            ax.set_xticks(x)
            ax.set_xticklabels(sl_df[col_name].astype(str), rotation=15, ha="right", fontsize=9)
            ax.set_ylabel("Конверсия, %")
            ax.set_title(f"Конверсия ad vs psa: {col_label}")
            ax.legend()
            ax.grid(axis="y", alpha=0.25)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            st.pyplot(fig)
            plt.close(fig)

        with col_tbl:
            st.markdown("**Детализация по сегментам (размеры групп и lift):**")
            st.dataframe(sl_df)

    hyp_df = load_csv_if_exists("hypotheses_summary.csv")
    if hyp_df is not None:
        with st.expander("Показать полную таблицу 4 гипотез с поправкой Холма"):
            st.dataframe(
                hyp_df[["id", "hypothesis", "criterion", "effect", "ci_95", "p_holm", "significant_holm"]]
            )

# ==================== ВКЛАДКА 2: ДИЗАЙН A/B И ROI ====================
with tab2:
    st.subheader("Планирование следующего A/B-теста (MDE и длительность)")

    col_d1, col_d2, col_d3 = st.columns(3)
    mde_pct = col_d1.slider("Ожидаемый относительный MDE (%):", min_value=2, max_value=40, value=10, step=1)
    daily_users = col_d2.number_input("Дневной трафик (пользователей/день):", min_value=1000, max_value=200000, value=20000, step=1000)
    alpha_val = col_d3.selectbox("Уровень значимости (alpha):", options=[0.01, 0.05, 0.10], index=1)

    p0 = float(df.loc[df["test_group"] == "psa", "converted"].mean())
    design = ExperimentDesign(alpha=alpha_val, power=0.80, seed=42)
    n_needed = design.n_proportion(p0, mde_pct / 100.0)
    days_raw = design.duration_days(n_needed, int(daily_users))
    weeks_rec = max(1, int(np.ceil(days_raw / 7)))

    m1, m2, m3 = st.columns(3)
    m1.metric("Базовая конверсия (psa)", f"{p0 * 100:.3f}%")
    m2.metric("Нужно в каждой группе (50/50)", f"{n_needed:,} чел.")
    m3.metric("Расчётная длительность", f"{days_raw} дн.", f"рекомендуем {weeks_rec} полн. нед. ({weeks_rec * 7} дн.)")

    if days_raw > 28:
        st.warning(
            "Длительность превышает 4 недели. По практике A/B-дизайна стоит рассмотреть более "
            "чувствительную прокси-метрику (например, клик / добавление в корзину) или проверять более крупный MDE."
        )
    else:
        st.success("Тест укладывается в рекомендуемый горизонт до 4 недель (проводим целыми неделями).")

    st.markdown("---")
    st.subheader("Сценарный калькулятор окупаемости рекламы (что если известны маржа и CPM?)")
    st.caption(
        "В исходном датасете нет цен товаров и стоимости показов — этот блок позволяет "
        "проверить, при каких экономических параметрах реклама окупается на выбранном срезе."
    )

    col_r1, col_r2 = st.columns(2)
    margin = col_r1.number_input("Средняя маржа с одной покупки (у.е.):", min_value=1.0, max_value=1000.0, value=50.0, step=5.0)
    cpm = col_r2.number_input("Стоимость 1 000 показов рекламы — CPM (у.е.):", min_value=0.1, max_value=100.0, value=5.0, step=0.5)

    if len(ad_sub) > 0 and len(psa_sub) > 0:
        lift_per_user = ad_sub["converted"].mean() - psa_sub["converted"].mean()
        avg_ads_ad = ad_sub["total_ads"].mean()
        incremental_rev_per_1000_users = lift_per_user * margin * 1000
        ad_cost_per_1000_users = (avg_ads_ad / 1000.0) * cpm * 1000
        net_profit_per_1000_users = incremental_rev_per_1000_users - ad_cost_per_1000_users
        roi_pct = (net_profit_per_1000_users / ad_cost_per_1000_users * 100) if ad_cost_per_1000_users > 0 else 0.0

        r1, r2, r3 = st.columns(3)
        r1.metric("Доп. маржа на 1 000 чел.", f"{incremental_rev_per_1000_users:,.1f} у.е.")
        r2.metric("Затраты на показы (1 000 чел.)", f"{ad_cost_per_1000_users:,.1f} у.е.", f"сред. {avg_ads_ad:.1f} показов")
        r3.metric("Чистый эффект на 1 000 чел.", f"{net_profit_per_1000_users:+,.1f} у.е.", f"ROI {roi_pct:+.1f}%")

# ==================== ВКЛАДКА 3: ML-МОДЕЛЬ И ПРОГНОЗ ====================
with tab3:
    st.subheader("Сравнение ML-моделей и простого правила")

    comp_df = load_csv_if_exists("model_comparison.csv")
    imp_df = load_csv_if_exists("feature_importance.csv")
    err_df = load_csv_if_exists("error_analysis.csv")
    model_rep = load_json_if_exists("model_report.json")

    if comp_df is not None:
        st.dataframe(comp_df)
        if model_rep is not None:
            ci = model_rep["uncertainty_95_ci"]
            st.info(
                f"**Лучшая модель по 5-fold CV:** `{model_rep['best_model_by_cv']}` "
                f"(Test PR-AUC = **{model_rep['best_model_metrics']['test_pr_auc']}**, 95% ДИ {ci['pr_auc_ci95']}; "
                f"Precision@20% = **{model_rep['best_model_metrics']['precision_at_20_pct']}%**, "
                f"охват покупателей = **{model_rep['best_model_metrics']['recall_at_20_pct']}%**). "
                f"Относительно простого правила по `total_ads` разница на срезе топ-20% составляет "
                f"**{model_rep['extra_buyers_vs_rule_in_top20']:+d}** покупателей "
                f"(95% ДИ разницы Precision@20%: {ci['diff_vs_rule_precision_at_20_pp_ci95']} п.п.)."
            )
    else:
        st.warning("Таблица сравнения моделей не найдена. Выполните `python -m src.train`.")

    col_i1, col_i2 = st.columns(2)
    if imp_df is not None:
        with col_i1:
            st.markdown("**Важность признаков (Permutation Importance):**")
            st.dataframe(imp_df)
    if err_df is not None:
        with col_i2:
            st.markdown("**Разбор ошибок на тесте (порог топ-20%):**")
            st.dataframe(err_df[["outcome", "count", "median_total_ads", "mean_proba"]])

    st.markdown("---")
    st.subheader("Интерактивный прогноз вероятности покупки для пользователя")

    model = get_model()
    if model is None:
        st.warning("Файл `models/best_model.joblib` ещё не создан. Запустите в терминале `python -m src.train`.")
    else:
        p1, p2, p3 = st.columns(3)
        user_ads = p1.slider("Число показов пользователю (total_ads):", min_value=1, max_value=300, value=60)
        user_day = p2.selectbox("День максимальной активности:", options=DAY_ORDER, index=0)
        user_hour = p3.slider("Час максимальной активности (0–23):", min_value=0, max_value=23, value=15)

        sample_ad = pd.DataFrame(
            [{"test_group": "ad", "total_ads": user_ads, "most_ads_day": user_day, "most_ads_hour": user_hour}]
        )
        sample_psa = pd.DataFrame(
            [{"test_group": "psa", "total_ads": user_ads, "most_ads_day": user_day, "most_ads_hour": user_hour}]
        )

        prob_ad = float(model.predict_proba(sample_ad)[0, 1])
        prob_psa = float(model.predict_proba(sample_psa)[0, 1])
        uplift_pp = (prob_ad - prob_psa) * 100

        k1, k2, k3 = st.columns(3)
        k1.metric("Вероятность покупки с рекламой (ad)", f"{prob_ad * 100:.2f}%")
        k2.metric("Вероятность без рекламы (psa)", f"{prob_psa * 100:.2f}%")
        k3.metric("Ожидаемый эффект рекламы (uplift)", f"{uplift_pp:+.2f} п.п.")
