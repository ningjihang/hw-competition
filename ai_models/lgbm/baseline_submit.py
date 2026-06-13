import os
import zipfile

import lightgbm as lgb
import numpy as np
import pandas as pd

BASE_DIR = r"C:\Users\27147\Downloads\华为比赛\1780886490950118786\线上阶段数据集\AI数据集"
TRAIN_PATH = os.path.join(BASE_DIR, "train_data.csv")
TEST_PATH = os.path.join(BASE_DIR, "test_data.csv")
PARAM_PATH = os.path.join(BASE_DIR, "parameter.csv")
WEATHER_PATH = os.path.join(BASE_DIR, "weather.csv")

WINDOW_SIZE = 24 * 14
HORIZON = 24
TRAIN_STEP = 24

TARGET_COLS = [
    "小区上行平均激活用户数",
    "小区下行平均激活用户数",
    "下行平均使用的PRB个数",
    "上行平均使用的PRB个数",
]

LAG_HOURS = [1, 2, 3, 6, 12, 24, 48, 72, 168]
ROLLING_HOURS = [6, 12, 24, 48, 72, 168]
SAME_HOUR_DAYS = [1, 2, 3, 7, 14]
DROP_COLS = ["小区名称", "时间"]
CATEGORICAL_FEATURES = ["cell_code", "scene_code", "天气编码", "target_month"]

DEFAULT_FEATURE_CONFIG = {
    "use_time": True,
    "use_cell": True,
    "use_weather": True,
    "use_recent_stats": True,
    "use_same_hour_stats": True,
}

LGB_PARAMS = {
    "objective": "regression",
    "metric": "l1",
    "learning_rate": 0.03,
    "num_leaves": 63,
    "min_child_samples": 30,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "reg_alpha": 0.1,
    "reg_lambda": 0.3,
    "random_state": 42,
    "n_estimators": 500,
    "num_threads": 1,
    "force_col_wise": True,
    "verbose": -1,
}


def rename_weather_columns(df):
    return df.rename(
        columns={
            "日期(date)": "日期",
            "天气(weather)": "天气",
            "最高温度 ℃(maxTemperature ℃)": "最高温度",
            "最低温度 ℃(minTemperature ℃)": "最低温度",
            "平均温度 ℃(averageTemperature ℃)": "平均温度",
            "相对湿度 %(relativeHumidity %)": "相对湿度",
            "绝对湿度 g/m³(absoluteHumidity g/m³)": "绝对湿度",
            "降水量 mm(precipitation mm)": "降水量",
            "风速 km/h(windSpeed km/h)": "风速",
            "最大风速 km/h(maxWindSpeed km/h)": "最大风速",
        }
    )


def safe_tail_value(series, steps_back):
    if len(series) >= steps_back:
        return float(series.iloc[-steps_back])
    return float(series.iloc[0])


def prepare_reference_tables(raw_train_df, raw_test_df, raw_param_df, raw_weather_df):
    all_cells = pd.Index(pd.concat([raw_train_df["小区名称"], raw_test_df["小区名称"]], ignore_index=True).unique())
    cell_code_map = {int(cell_id): idx for idx, cell_id in enumerate(sorted(all_cells.tolist()))}

    param_df = raw_param_df.copy()
    param_df["scene_code"], _ = pd.factorize(param_df["覆盖场景"])
    param_df["小区名称"] = param_df["小区名称"].astype(int)
    param_df["cell_code"] = param_df["小区名称"].map(cell_code_map).fillna(-1).astype(int)

    weather_df = raw_weather_df.copy()
    weather_df["日期"] = pd.to_datetime(weather_df["日期"].astype(str), format="%Y%m%d", errors="coerce").dt.normalize()
    weather_numeric_cols = ["最高温度", "最低温度", "平均温度", "相对湿度", "绝对湿度", "降水量", "风速", "最大风速"]
    for col in weather_numeric_cols:
        weather_df[col] = pd.to_numeric(weather_df[col], errors="coerce")
    weather_df["天气编码"], _ = pd.factorize(weather_df["天气"])
    weather_feature_cols = ["天气编码"] + weather_numeric_cols
    weather_df = weather_df[["日期"] + weather_feature_cols].sort_values("日期")
    weather_df[weather_feature_cols] = weather_df[weather_feature_cols].fillna(weather_df[weather_feature_cols].median(numeric_only=True))
    default_weather = weather_df.iloc[-1][weather_feature_cols].to_dict()
    weather_lookup = weather_df.set_index("日期")[weather_feature_cols].to_dict("index")
    return param_df, weather_df, weather_numeric_cols, default_weather, weather_lookup, cell_code_map


def prepare_dataset(df, param_df, weather_df, weather_numeric_cols, default_weather, cell_code_map):
    data = df.copy()
    data["小区名称"] = data["小区名称"].astype(int)
    for col in TARGET_COLS:
        data[col] = pd.to_numeric(data[col].replace("NIL", np.nan), errors="coerce")
        data[col] = data.groupby("小区名称")[col].transform(lambda x: x.interpolate(limit_direction="both"))
    data["时间"] = pd.to_datetime(data["时间"])
    data["日期"] = data["时间"].dt.normalize()
    data["cell_code"] = data["小区名称"].map(cell_code_map).fillna(-1).astype(int)
    data = data.merge(
        param_df[["小区名称", "cell_code", "scene_code", "方位角", "横坐标（KM）", "纵坐标（KM）"]],
        on=["小区名称", "cell_code"],
        how="left",
    )
    data = data.merge(weather_df, on="日期", how="left")
    data["scene_code"] = data["scene_code"].fillna(-1).astype(int)
    data["方位角"] = data["方位角"].fillna(-1)
    data["横坐标（KM）"] = data["横坐标（KM）"].fillna(-1)
    data["纵坐标（KM）"] = data["纵坐标（KM）"].fillna(-1)
    data["天气编码"] = data["天气编码"].fillna(default_weather["天气编码"]).astype(int)
    for col in weather_numeric_cols:
        data[col] = data[col].fillna(default_weather[col])
    return data.sort_values(["小区名称", "时间"]).reset_index(drop=True)


def load_prepared_data():
    raw_train_df = pd.read_csv(TRAIN_PATH)
    raw_test_df = pd.read_csv(TEST_PATH)
    raw_param_df = pd.read_csv(PARAM_PATH).rename(columns={"标准小区名称": "小区名称"})
    raw_weather_df = rename_weather_columns(pd.read_csv(WEATHER_PATH))
    param_df, weather_df, weather_numeric_cols, default_weather, weather_lookup, cell_code_map = prepare_reference_tables(
        raw_train_df, raw_test_df, raw_param_df, raw_weather_df
    )
    train_df = prepare_dataset(raw_train_df, param_df, weather_df, weather_numeric_cols, default_weather, cell_code_map)
    test_df = prepare_dataset(raw_test_df, param_df, weather_df, weather_numeric_cols, default_weather, cell_code_map)
    return train_df, test_df, weather_lookup, default_weather


def build_block_features(block_df, target_start_time, weather_lookup, default_weather, feature_config=None):
    feature_config = feature_config or DEFAULT_FEATURE_CONFIG
    block_df = block_df.sort_values("时间").reset_index(drop=True)
    history_df = block_df[["时间"] + TARGET_COLS].copy().set_index("时间").sort_index()

    cell_row = block_df.iloc[-1]
    base_feat = {"小区名称": int(cell_row["小区名称"])}
    if feature_config["use_cell"]:
        base_feat.update(
            {
                "cell_code": int(cell_row["cell_code"]),
                "scene_code": int(cell_row["scene_code"]),
                "方位角": float(cell_row["方位角"]),
                "横坐标（KM）": float(cell_row["横坐标（KM）"]),
                "纵坐标（KM）": float(cell_row["纵坐标（KM）"]),
            }
        )

    recent_feature_map = {}
    if feature_config["use_recent_stats"]:
        for col in TARGET_COLS:
            series = history_df[col]
            col_features = {}
            for lag in LAG_HOURS:
                col_features[f"{col}_lag_{lag}"] = safe_tail_value(series, lag)
            for window in ROLLING_HOURS:
                tail = series.tail(window)
                col_features[f"{col}_roll_mean_{window}"] = float(tail.mean())
                col_features[f"{col}_roll_std_{window}"] = float(tail.std(ddof=0))
                col_features[f"{col}_roll_min_{window}"] = float(tail.min())
                col_features[f"{col}_roll_max_{window}"] = float(tail.max())
            col_features[f"{col}_diff_1_24"] = col_features[f"{col}_lag_1"] - col_features[f"{col}_lag_24"]
            col_features[f"{col}_diff_24_168"] = col_features[f"{col}_lag_24"] - col_features[f"{col}_lag_168"]
            col_features[f"{col}_mean_all"] = float(series.mean())
            recent_feature_map[col] = col_features

    same_hour_feature_map = {}
    if feature_config["use_same_hour_stats"]:
        for col in TARGET_COLS:
            hour_map = {}
            for hour in range(24):
                hour_series = block_df.loc[block_df["时间"].dt.hour == hour, col].reset_index(drop=True)
                hour_features = {
                    f"{col}_same_hour_mean_3": float(hour_series.tail(3).mean()),
                    f"{col}_same_hour_mean_7": float(hour_series.tail(7).mean()),
                    f"{col}_same_hour_mean_14": float(hour_series.mean()),
                    f"{col}_same_hour_std_14": float(hour_series.std(ddof=0)),
                }
                for day in SAME_HOUR_DAYS:
                    hour_features[f"{col}_same_hour_lag_{day}d"] = float(hour_series.iloc[-day]) if len(hour_series) >= day else float(hour_series.iloc[0])
                hour_map[hour] = hour_features
            same_hour_feature_map[col] = hour_map

    features = []
    for horizon_idx in range(HORIZON):
        target_time = target_start_time + pd.Timedelta(hours=horizon_idx)
        target_hour = target_time.hour
        target_weekday = target_time.weekday()
        feat = dict(base_feat)
        feat["时间"] = target_time

        if feature_config["use_time"]:
            feat.update(
                {
                    "horizon": horizon_idx + 1,
                    "target_hour": target_hour,
                    "target_weekday": target_weekday,
                    "target_month": target_time.month,
                    "is_weekend": int(target_weekday >= 5),
                    "hour_sin": np.sin(2 * np.pi * target_hour / 24.0),
                    "hour_cos": np.cos(2 * np.pi * target_hour / 24.0),
                    "weekday_sin": np.sin(2 * np.pi * target_weekday / 7.0),
                    "weekday_cos": np.cos(2 * np.pi * target_weekday / 7.0),
                    "horizon_sin": np.sin(2 * np.pi * (horizon_idx + 1) / HORIZON),
                    "horizon_cos": np.cos(2 * np.pi * (horizon_idx + 1) / HORIZON),
                }
            )

        if feature_config["use_weather"]:
            feat.update(weather_lookup.get(target_time.normalize(), default_weather))
        if feature_config["use_recent_stats"]:
            for col in TARGET_COLS:
                feat.update(recent_feature_map[col])
        if feature_config["use_same_hour_stats"]:
            for col in TARGET_COLS:
                feat.update(same_hour_feature_map[col][target_hour])
        features.append(feat)
    return pd.DataFrame(features)


def collect_train_valid_windows(train_df, weather_lookup, default_weather, reserve_last_window=True, feature_config=None):
    feature_config = feature_config or DEFAULT_FEATURE_CONFIG
    train_feature_blocks, train_target_blocks = [], []
    valid_feature_blocks, valid_target_blocks = [], []

    for _, cell_df in train_df.groupby("小区名称"):
        cell_df = cell_df.sort_values("时间").reset_index(drop=True)
        max_start = len(cell_df) - WINDOW_SIZE - HORIZON
        if max_start < 0:
            continue
        starts = list(range(0, max_start + 1, TRAIN_STEP))
        train_starts = starts[:-1] if reserve_last_window else starts
        for start in train_starts:
            block_df = cell_df.iloc[start : start + WINDOW_SIZE].copy()
            target_df = cell_df.iloc[start + WINDOW_SIZE : start + WINDOW_SIZE + HORIZON].copy()
            train_feature_blocks.append(build_block_features(block_df, target_df["时间"].iloc[0], weather_lookup, default_weather, feature_config))
            train_target_blocks.append(target_df[TARGET_COLS].reset_index(drop=True))
        if reserve_last_window:
            start = starts[-1]
            block_df = cell_df.iloc[start : start + WINDOW_SIZE].copy()
            target_df = cell_df.iloc[start + WINDOW_SIZE : start + WINDOW_SIZE + HORIZON].copy()
            valid_feature_blocks.append(build_block_features(block_df, target_df["时间"].iloc[0], weather_lookup, default_weather, feature_config))
            valid_target_blocks.append(target_df[["时间", "小区名称"] + TARGET_COLS].reset_index(drop=True))

    train_x = pd.concat(train_feature_blocks, ignore_index=True)
    train_y = pd.concat(train_target_blocks, ignore_index=True)
    valid_x = pd.concat(valid_feature_blocks, ignore_index=True) if valid_feature_blocks else None
    valid_y = pd.concat(valid_target_blocks, ignore_index=True) if valid_target_blocks else None
    return train_x, train_y, valid_x, valid_y


def collect_test_windows(test_df, weather_lookup, default_weather, feature_config=None):
    feature_config = feature_config or DEFAULT_FEATURE_CONFIG
    test_feature_blocks = []
    for start in range(0, len(test_df), WINDOW_SIZE):
        block_df = test_df.iloc[start : start + WINDOW_SIZE].copy()
        if len(block_df) != WINDOW_SIZE:
            continue
        target_start_time = block_df["时间"].iloc[-1] + pd.Timedelta(hours=1)
        test_feature_blocks.append(build_block_features(block_df, target_start_time, weather_lookup, default_weather, feature_config))
    return pd.concat(test_feature_blocks, ignore_index=True)


def score_mape_auc(y_true_df, y_pred_df):
    thresholds = y_true_df[TARGET_COLS].quantile(0.05)
    valid_mask = (y_true_df[TARGET_COLS] >= thresholds).all(axis=1)
    filtered_true = y_true_df.loc[valid_mask, TARGET_COLS]
    filtered_pred = y_pred_df.loc[valid_mask, TARGET_COLS]
    row_mape = (filtered_pred - filtered_true).abs().div(filtered_true).mean(axis=1)
    ratios = [float((row_mape < t).mean()) for t in [0.2, 0.3, 0.4, 0.5]]
    return {
        "score": 0.25 * sum(ratios),
        "valid_rows": int(valid_mask.sum()),
        "all_rows": int(len(valid_mask)),
        "ratio_lt_0.2": ratios[0],
        "ratio_lt_0.3": ratios[1],
        "ratio_lt_0.4": ratios[2],
        "ratio_lt_0.5": ratios[3],
        "row_mape_mean": float(row_mape.mean()),
        "thresholds": thresholds.to_dict(),
    }


def fit_models(train_x, train_y, infer_x, params=None, return_models=False):
    params = dict(LGB_PARAMS if params is None else params)
    x_train = train_x.drop(columns=DROP_COLS, errors="ignore")
    x_infer = infer_x.drop(columns=DROP_COLS, errors="ignore")
    categorical = [col for col in CATEGORICAL_FEATURES if col in x_train.columns]
    predictions = {}
    models = {}
    for col in TARGET_COLS:
        model = lgb.LGBMRegressor(**params)
        model.fit(x_train, train_y[col], categorical_feature=categorical)
        predictions[col] = np.clip(model.predict(x_infer), a_min=0, a_max=None)
        if return_models:
            models[col] = model
    if return_models:
        return predictions, models
    return predictions


def build_prediction_df(meta_df, predictions):
    result_df = pd.DataFrame({"时间": meta_df["时间"].dt.strftime("%Y/%m/%d %H:%M"), "小区名称": meta_df["小区名称"]})
    for col in TARGET_COLS:
        result_df[col] = predictions[col]
    return result_df[["时间", "小区名称"] + TARGET_COLS]


def run_submission():
    print("[1/4] 加载并预处理数据...")
    train_df, test_df, weather_lookup, default_weather = load_prepared_data()
    print("[2/4] 构建全量训练窗口...")
    full_train_x, full_train_y, _, _ = collect_train_valid_windows(
        train_df, weather_lookup, default_weather, reserve_last_window=False, feature_config=DEFAULT_FEATURE_CONFIG
    )
    print(f"全量训练样本量: {len(full_train_x)}")
    print("[3/4] 构建测试样本并训练模型...")
    test_x = collect_test_windows(test_df, weather_lookup, default_weather, feature_config=DEFAULT_FEATURE_CONFIG)
    predictions = fit_models(full_train_x, full_train_y, test_x)
    results_df = build_prediction_df(test_x, predictions)
    results_df.to_csv("results.csv", index=False)
    print(f"结果文件已生成，共 {len(results_df)} 行。")
    print("[4/4] 打包提交文件...")
    with zipfile.ZipFile("submission.zip", "w", zipfile.ZIP_DEFLATED) as zipf:
        zipf.write("results.csv")
        zipf.write("baseline_submit.py")
    print("打包完成：submission.zip")


if __name__ == "__main__":
    run_submission()
