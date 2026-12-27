"""Обучение, кросс-валидация, сравнение моделей, оценка неопределённости и разбор ошибок."""

import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from src.config import (
    CV_FOLDS,
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TEST_SIZE,
    TOP_K_FRACTION,
)
from src.data import load_clean_data
from src.features import RAW_FEATURE_COLS, build_model_pipeline


def precision_recall_at_k(
    y_true: np.ndarray,
    scores: np.ndarray,
    k_frac: float = TOP_K_FRACTION,
) -> tuple[float, float, int, int]:
    """Считает Precision@k и Recall@k при отборе верхней доли k_frac по скору."""
    y_arr = np.asarray(y_true, dtype=int)
    s_arr = np.asarray(scores, dtype=float)
    k = max(1, int(np.floor(len(y_arr) * k_frac)))
    top_idx = np.argsort(-s_arr, kind="mergesort")[:k]
    hits = int(y_arr[top_idx].sum())
    total_pos = int(y_arr.sum())
    precision = hits / k
    recall = hits / total_pos if total_pos > 0 else 0.0
    return float(precision), float(recall), int(k), hits


def evaluate_simple_rule_cv(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv: StratifiedKFold,
) -> tuple[float, float]:
    """Оценивает простое правило (ранжирование по total_ads) на тех же фолдах CV."""
    scores = []
    for _, val_idx in cv.split(X_train, y_train):
        y_val = y_train[val_idx]
        s_val = X_train.iloc[val_idx]["total_ads"].values.astype(float)
        scores.append(average_precision_score(y_val, s_val))
    return float(np.mean(scores)), float(np.std(scores))


def bootstrap_test_uncertainty(
    y_test: np.ndarray,
    best_scores: np.ndarray,
    rule_scores: np.ndarray,
    n_iter: int = 200,
    seed: int = RANDOM_STATE,
) -> dict:
    """95% бутстреп-ДИ на отложенном тесте для метрик лучшей модели и разницы с правилом."""
    rng = np.random.default_rng(seed)
    n = len(y_test)
    pr_list, roc_list, p20_list, diff_p20_list = [], [], [], []

    for _ in range(n_iter):
        idx = rng.integers(0, n, size=n)
        yb = y_test[idx]
        sb = best_scores[idx]
        sr = rule_scores[idx]
        pr_list.append(average_precision_score(yb, sb))
        roc_list.append(roc_auc_score(yb, sb))
        pm, _, _, _ = precision_recall_at_k(yb, sb, TOP_K_FRACTION)
        pr, _, _, _ = precision_recall_at_k(yb, sr, TOP_K_FRACTION)
        p20_list.append(pm)
        diff_p20_list.append(pm - pr)

    def _ci(arr: list[float]) -> list[float]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    return {
        "pr_auc_ci95": _ci(pr_list),
        "roc_auc_ci95": _ci(roc_list),
        "precision_at_20_ci95": _ci(p20_list),
        "diff_vs_rule_precision_at_20_pp_ci95": [
    round(float(v) * 100, 3) for v in np.percentile(diff_p20_list, [2.5, 97.5])
],
    }


def analyze_errors(
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    proba: np.ndarray,
    k_frac: float = TOP_K_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Разбор ошибок лучшей модели при бизнес-пороге отбора топ-20%."""
    k = max(1, int(np.floor(len(y_test) * k_frac)))
    top_idx = np.argsort(-proba, kind="mergesort")[:k]
    pred_top = np.zeros(len(y_test), dtype=int)
    pred_top[top_idx] = 1

    err_df = X_test.copy().reset_index(drop=True)
    err_df["y_true"] = y_test
    err_df["proba"] = proba
    err_df["pred_top20"] = pred_top
    err_df["is_ad"] = (err_df["test_group"] == "ad").astype(int)
    err_df["is_weekend"] = err_df["most_ads_day"].isin(["Saturday", "Sunday"]).astype(int)

    conditions = [
        (err_df["y_true"] == 1) & (err_df["pred_top20"] == 1),
        (err_df["y_true"] == 0) & (err_df["pred_top20"] == 1),
        (err_df["y_true"] == 1) & (err_df["pred_top20"] == 0),
        (err_df["y_true"] == 0) & (err_df["pred_top20"] == 0),
    ]
    labels = ["TP (поймали покупателя)", "FP (ложная тревога)", "FN (упустили покупателя)", "TN (верно отсекли)"]
    err_df["outcome"] = np.select(conditions, labels, default="other")

    summary = (
        err_df.groupby("outcome")
        .agg(
            count=("y_true", "size"),
            mean_total_ads=("total_ads", "mean"),
            median_total_ads=("total_ads", "median"),
            share_ad_pct=("is_ad", lambda s: s.mean() * 100),
            share_weekend_pct=("is_weekend", lambda s: s.mean() * 100),
            mean_hour=("most_ads_hour", "mean"),
            mean_proba=("proba", "mean"),
        )
        .reindex(labels)
        .round(3)
        .reset_index()
    )

    # Примеры самых «уверенных» ошибок FP и самых неожиданных покупок FN
    top_fp = (
        err_df[err_df["outcome"] == "FP (ложная тревога)"]
        .sort_values("proba", ascending=False)[
            ["test_group", "total_ads", "most_ads_day", "most_ads_hour", "proba"]
        ]
        .head(5)
    )
    top_fn = (
        err_df[err_df["outcome"] == "FN (упустили покупателя)"]
        .sort_values("proba", ascending=True)[
            ["test_group", "total_ads", "most_ads_day", "most_ads_hour", "proba"]
        ]
        .head(5)
    )
    return summary, top_fp, top_fn


def save_model_plots(
    y_test: np.ndarray,
    test_scores_map: dict[str, np.ndarray],
    imp_df: pd.DataFrame,
    err_summary: pd.DataFrame,
) -> None:
    """Сохраняет 2 графика по моделированию: PR/ROC-кривые и важность + разбор ошибок."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    # График 6: PR-кривая и ROC-кривая
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for name, scores in test_scores_map.items():
        prec, rec, _ = precision_recall_curve(y_test, scores)
        ap = average_precision_score(y_test, scores)
        axes[0].plot(rec, prec, lw=1.8, label=f"{name} (AP={ap:.3f})")

        fpr, tpr, _ = roc_curve(y_test, scores)
        auc = roc_auc_score(y_test, scores)
        axes[1].plot(fpr, tpr, lw=1.8, label=f"{name} (AUC={auc:.3f})")

    axes[0].set_title("Precision-Recall кривые (отложенный тест)")
    axes[0].set_xlabel("Recall (полнота)")
    axes[0].set_ylabel("Precision (точность)")
    axes[0].legend(fontsize=8)

    axes[1].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    axes[1].set_title("ROC-кривые (отложенный тест)")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "06_model_pr_roc_curves.png")
    plt.close()

    # График 7: Permutation Importance и медиана показов по типам ошибок
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    imp_sorted = imp_df.sort_values("importance_mean")
    axes[0].barh(
        imp_sorted["feature"],
        imp_sorted["importance_mean"],
        xerr=imp_sorted["importance_std"],
        color="#4C78A8",
        capsize=4,
    )
    axes[0].set_title("Важность признаков (Permutation Importance, PR-AUC)")
    axes[0].set_xlabel("Падение PR-AUC при перемешивании признака")

    short_labels = ["TP", "FP", "FN", "TN"]
    colors = ["#54A24B", "#E45756", "#F58518", "#9D9D9D"]
    axes[1].bar(short_labels, err_summary["median_total_ads"], color=colors, width=0.55)
    for i, val in enumerate(err_summary["median_total_ads"]):
        axes[1].text(i, val + 1.5, f"{val:.0f}", ha="center", fontweight="bold")
    axes[1].set_title("Разбор ошибок: медианное число показов (топ-20%)")
    axes[1].set_ylabel("Медиана total_ads")
    axes[1].set_xlabel("Тип исхода на тесте")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "07_feature_importance_and_errors.png")
    plt.close()


def run_training() -> dict:
    """Полный воспроизводимый цикл обучения, оценки и сохранения артефактов."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_clean_data()
    X = df[RAW_FEATURE_COLS].copy()
    y = df["converted"].values.astype(int)

    # Стратифицированное разбиение 80/20 (т.к. календарных дат нет, а класс редкий ~2.5%)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # 1. Простое бизнес-правило: отбор по наибольшему числу показов total_ads
    rule_cv_mean, rule_cv_std = evaluate_simple_rule_cv(X_train, y_train, cv)
    rule_test_scores = X_test["total_ads"].values.astype(float)
    rule_p20, rule_r20, k_test, rule_hits = precision_recall_at_k(y_test, rule_test_scores)

    rows = [
        {
            "model": "Простое правило (total_ads)",
            "cv_pr_auc_mean": round(rule_cv_mean, 4),
            "cv_pr_auc_std": round(rule_cv_std, 4),
            "test_pr_auc": round(float(average_precision_score(y_test, rule_test_scores)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, rule_test_scores)), 4),
            "precision_at_20_pct": round(rule_p20 * 100, 3),
            "recall_at_20_pct": round(rule_r20 * 100, 2),
            "buyers_in_top20": rule_hits,
            "seconds": 0.1,
        }
    ]
    test_scores_map = {"Простое правило": rule_test_scores}

    # 2. Модели в Pipeline (Dummy + 3 ML-модели)
    candidates = [
        ("DummyClassifier (случайный)", DummyClassifier(strategy="prior"), False),
        ("LogisticRegression", LogisticRegression(max_iter=300, random_state=RANDOM_STATE), True),
        (
            "HistGradientBoosting",
            HistGradientBoostingClassifier(
                max_iter=120,
                max_depth=5,
                learning_rate=0.05,
                random_state=RANDOM_STATE,
            ),
            False,
        ),
        (
            "RandomForest",
            RandomForestClassifier(
                n_estimators=60,
                max_depth=8,
                max_samples=0.25,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            False,
        ),
    ]

    fitted_models = {}
    best_ml_name = None
    best_cv_score = -1.0

    for name, est, scale_num in candidates:
        t0 = time.perf_counter()
        pipe = build_model_pipeline(est, scale_numeric=scale_num)

        # Выбор лучшей модели строго на кросс-валидации по обучающей выборке!
        cv_scores = cross_val_score(
            pipe, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=1
        )
        pipe.fit(X_train, y_train)
        proba_test = pipe.predict_proba(X_test)[:, 1]
        elapsed = time.perf_counter() - t0

        p20, r20, _, hits = precision_recall_at_k(y_test, proba_test)
        cv_mean = float(cv_scores.mean())
        cv_std = float(cv_scores.std())

        rows.append(
            {
                "model": name,
                "cv_pr_auc_mean": round(cv_mean, 4),
                "cv_pr_auc_std": round(cv_std, 4),
                "test_pr_auc": round(float(average_precision_score(y_test, proba_test)), 4),
                "test_roc_auc": round(float(roc_auc_score(y_test, proba_test)), 4),
                "precision_at_20_pct": round(p20 * 100, 3),
                "recall_at_20_pct": round(r20 * 100, 2),
                "buyers_in_top20": hits,
                "seconds": round(elapsed, 1),
            }
        )
        fitted_models[name] = (pipe, proba_test)
        test_scores_map[name] = proba_test

        if name != "DummyClassifier (случайный)" and cv_mean > best_cv_score:
            best_cv_score = cv_mean
            best_ml_name = name

    comparison_df = pd.DataFrame(rows).sort_values("cv_pr_auc_mean", ascending=False).reset_index(drop=True)
    comparison_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    # 3. Детальная оценка лучшей (по CV) модели на отложенном тесте
    best_pipe, best_proba = fitted_models[best_ml_name]
    joblib.dump(best_pipe, MODELS_DIR / "best_model.joblib")

    uncertainty = bootstrap_test_uncertainty(y_test, best_proba, rule_test_scores, n_iter=200)

    # 4. Важность признаков методом перестановок (на исходных 4 столбцах)
    perm = permutation_importance(
        best_pipe,
        X_test,
        y_test,
        n_repeats=5,
        random_state=RANDOM_STATE,
        scoring="average_precision",
    )
    imp_df = (
        pd.DataFrame(
            {
                "feature": RAW_FEATURE_COLS,
                "importance_mean": perm.importances_mean.round(5),
                "importance_std": perm.importances_std.round(5),
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    imp_df.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)

    # 5. Разбор ошибок на пороге топ-20%
    err_summary, top_fp, top_fn = analyze_errors(X_test, y_test, best_proba)
    err_summary.to_csv(REPORTS_DIR / "error_analysis.csv", index=False)

    # 6. Графики
    save_model_plots(y_test, test_scores_map, imp_df, err_summary)

    # 7. Сохранение сводного JSON-отчёта
    best_row = comparison_df[comparison_df["model"] == best_ml_name].iloc[0].to_dict()
    rule_row = comparison_df[comparison_df["model"] == "Простое правило (total_ads)"].iloc[0].to_dict()
    report = {
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "top_k_test_users": int(k_test),
        "positive_rate_test_pct": round(float(y_test.mean() * 100), 3),
        "best_model_by_cv": best_ml_name,
        "best_model_metrics": best_row,
        "simple_rule_metrics": rule_row,
        "extra_buyers_vs_rule_in_top20": int(best_row["buyers_in_top20"] - rule_row["buyers_in_top20"]),
        "uncertainty_95_ci": uncertainty,
        "top_fp_examples": top_fp.round(4).to_dict(orient="records"),
        "top_fn_examples": top_fn.round(4).to_dict(orient="records"),
    }
    (REPORTS_DIR / "model_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== 1. СРАВНЕНИЕ МОДЕЛЕЙ (выбор лучшей строго по CV PR-AUC) ===")
    print(comparison_df.to_string(index=False))

    print(f"\n=== 2. ЛУЧШАЯ МОДЕЛЬ ПО CV: {best_ml_name} ===")
    print("95% бутстреп-ДИ на отложенном тесте:", uncertainty)
    print(
        f"Дополнительных покупателей среди топ-20% ({k_test:,} чел.) "
        f"относительно простого правила: {report['extra_buyers_vs_rule_in_top20']:+d}"
    )

    print("\n=== 3. ВАЖНОСТЬ ПРИЗНАКОВ (Permutation Importance) ===")
    print(imp_df.to_string(index=False))

    print("\n=== 4. РАЗБОР ОШИБОК (отбор топ-20% на тесте) ===")
    print(err_summary.to_string(index=False))
    print("\nТоп-5 самых уверенных ложных тревог (FP):")
    print(top_fp.round(4).to_string(index=False))
    print("\nТоп-5 упущенных покупателей с наименьшим скором (FN):")
    print(top_fn.round(4).to_string(index=False))

    return report


if __name__ == "__main__":
    run_training()
