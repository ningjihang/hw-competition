import pandas as pd
import lightgbm as lgb
import os

from baseline_submit import (
    CATEGORICAL_FEATURES,
    DEFAULT_FEATURE_CONFIG,
    DROP_COLS,
    LGB_PARAMS,
    TARGET_COLS,
    collect_train_valid_windows,
    fit_models,
    load_prepared_data,
    score_mape_auc,
)

MAX_VALIDATE_CELLS = int(os.getenv("MAX_VALIDATE_CELLS", "0"))
VALIDATE_MODE = os.getenv("VALIDATE_MODE", "ablation")
SINGLE_EXPERIMENT = os.getenv("SINGLE_EXPERIMENT", "").strip()
VALIDATION_PARAMS = {
    **LGB_PARAMS,
    "n_estimators": 60,
}

ABLATION_EXPERIMENTS = {
    "all_features": DEFAULT_FEATURE_CONFIG,
    "no_weather": {**DEFAULT_FEATURE_CONFIG, "use_weather": False},
    "no_cell": {**DEFAULT_FEATURE_CONFIG, "use_cell": False},
    "no_same_hour": {**DEFAULT_FEATURE_CONFIG, "use_same_hour_stats": False},
    "no_recent_stats": {**DEFAULT_FEATURE_CONFIG, "use_recent_stats": False},
}

COMPARE_EXPERIMENTS = {
    "all_features": DEFAULT_FEATURE_CONFIG,
    "no_weather": {**DEFAULT_FEATURE_CONFIG, "use_weather": False},
}


def run_naive_baseline(train_df):
    y_true_parts = []
    y_pred_parts = []
    for _, cell_df in train_df.groupby("小区名称"):
        cell_df = cell_df.sort_values("时间").reset_index(drop=True)
        max_start = len(cell_df) - 24 * 14 - 24
        if max_start < 0:
            continue
        starts = list(range(0, max_start + 1, 24))
        start = starts[-1]
        block_df = cell_df.iloc[start : start + 24 * 14].copy()
        target_df = cell_df.iloc[start + 24 * 14 : start + 24 * 14 + 24].copy()
        pred_df = block_df.iloc[-24:][TARGET_COLS].reset_index(drop=True)
        y_true_parts.append(target_df[["时间", "小区名称"] + TARGET_COLS].reset_index(drop=True))
        y_pred_parts.append(pred_df)

    y_true_df = pd.concat(y_true_parts, ignore_index=True)
    y_pred_df = pd.concat(y_pred_parts, ignore_index=True)
    score_info = score_mape_auc(y_true_df, y_pred_df)
    return {"experiment": "naive_yesterday", **score_info}


def run_lgbm_experiment(train_df, weather_lookup, default_weather, feature_config):
    train_x, train_y, valid_x, valid_y = collect_train_valid_windows(
        train_df,
        weather_lookup,
        default_weather,
        reserve_last_window=True,
        feature_config=feature_config,
    )
    predictions = fit_models(
        train_x,
        train_y,
        valid_x,
        params=VALIDATION_PARAMS,
    )
    pred_df = pd.DataFrame(predictions)
    score_info = score_mape_auc(valid_y, pred_df)
    x_train = train_x.drop(columns=DROP_COLS, errors="ignore")
    categorical = [col for col in CATEGORICAL_FEATURES if col in x_train.columns]
    imp_model = lgb.LGBMRegressor(**VALIDATION_PARAMS)
    imp_model.fit(x_train, train_y["下行平均使用的PRB个数"], categorical_feature=categorical)
    importance_df = pd.DataFrame(
        {
            "feature": x_train.columns,
            "importance": imp_model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    return score_info, importance_df


def main():
    train_df, _, weather_lookup, default_weather = load_prepared_data()
    if MAX_VALIDATE_CELLS > 0:
        selected_cells = sorted(train_df["小区名称"].unique().tolist())[:MAX_VALIDATE_CELLS]
        train_df = train_df[train_df["小区名称"].isin(selected_cells)].copy()
    else:
        selected_cells = sorted(train_df["小区名称"].unique().tolist())

    experiments = ABLATION_EXPERIMENTS if VALIDATE_MODE == "ablation" else COMPARE_EXPERIMENTS
    if SINGLE_EXPERIMENT:
        experiments = {SINGLE_EXPERIMENT: experiments[SINGLE_EXPERIMENT]}
    results = [run_naive_baseline(train_df)]
    full_importance_df = None

    for name, config in experiments.items():
        print(f"running: {name}", flush=True)
        score_info, importance_df = run_lgbm_experiment(train_df, weather_lookup, default_weather, config)
        results.append({"experiment": name, **score_info})
        pd.DataFrame(results).to_csv("feature_ablation_checkpoint.csv", index=False)
        if name == "all_features":
            full_importance_df = importance_df

    result_df = pd.DataFrame(results).sort_values("score", ascending=False)
    result_df.to_csv("feature_ablation.csv", index=False)

    with open("feature_ablation.txt", "w", encoding="utf-8") as f:
        f.write(
            f"本地验证结果（mode={VALIDATE_MODE}, 小区数={len(selected_cells)}）\n"
        )
        for _, row in result_df.iterrows():
            f.write(
                f"{row['experiment']}: score={row['score']:.6f}, "
                f"rows={int(row['valid_rows'])}/{int(row['all_rows'])}, "
                f"mape={row['row_mape_mean']:.6f}\n"
            )

    if full_importance_df is not None:
        full_importance_df.head(50).to_csv("feature_importance_top50.csv", index=False)

    print(result_df[["experiment", "score", "row_mape_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
