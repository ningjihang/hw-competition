"""Local PyTorch LSTM submission generator.

Random seed for reproducibility: 42 by default via the SEED environment variable.
"""

import os
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from baseline_submit import HORIZON, TARGET_COLS, WINDOW_SIZE, build_prediction_df, load_prepared_data
from lstm_validate import (
    BATCH_SIZE,
    HIDDEN_SIZE,
    LEARNING_RATE,
    NUM_LAYERS,
    SEED,  # Random seed for reproducibility: default 42.
    STATIC_CONT_COLS,
    WEIGHT_DECAY,
    WEATHER_COLS,
    Seq2SeqLSTM,
    SequenceWindowDataset,
    build_time_features,
    fit_normalizer_from_samples,
    set_seed,
    to_device,
)

LSTM_EPOCHS = int(os.getenv("LSTM_EPOCHS", "15"))
TRAIN_DEVICE = os.getenv("LSTM_TRAIN_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
INFER_DEVICE = os.getenv("LSTM_INFER_DEVICE", "cpu")


def build_future_cov(target_times, baseline_raw, weather_lookup, default_weather):
    baseline_log = np.log1p(np.clip(baseline_raw, a_min=0.0, a_max=None)).astype(np.float32)
    target_times = pd.to_datetime(target_times)
    future_time_features = build_time_features(pd.Series(target_times))
    future_weather = np.array(
        [
            [weather_lookup.get(ts.normalize(), default_weather)[col] for col in WEATHER_COLS]
            for ts in target_times
        ],
        dtype=np.float32,
    )
    future_cov = np.concatenate([baseline_log, future_time_features, future_weather], axis=1).astype(np.float32)
    return baseline_log, future_cov


def make_train_sample(block_df, target_df, weather_lookup, default_weather):
    history_targets = np.log1p(np.clip(block_df[TARGET_COLS].to_numpy(dtype=np.float32), a_min=0.0, a_max=None))
    past_time_features = build_time_features(block_df["时间"])
    past_weather_features = block_df[WEATHER_COLS].to_numpy(dtype=np.float32)
    past_seq = np.concatenate([history_targets, past_time_features, past_weather_features], axis=1).astype(np.float32)

    baseline_raw = block_df[TARGET_COLS].tail(HORIZON).to_numpy(dtype=np.float32)
    baseline_log, future_cov = build_future_cov(target_df["时间"], baseline_raw, weather_lookup, default_weather)

    target_raw = target_df[TARGET_COLS].to_numpy(dtype=np.float32)
    target_log = np.log1p(np.clip(target_raw, a_min=0.0, a_max=None))
    target_residual = (target_log - baseline_log).astype(np.float32)

    static_cont = block_df[STATIC_CONT_COLS].iloc[-1].to_numpy(dtype=np.float32)
    cell_code = int(block_df["cell_code"].iloc[-1]) + 1
    scene_code = int(block_df["scene_code"].iloc[-1]) + 1

    return {
        "past_seq": past_seq,
        "future_cov": future_cov,
        "target_residual": target_residual,
        "baseline_log": baseline_log.astype(np.float32),
        "static_cont": static_cont.astype(np.float32),
        "cell_code": cell_code,
        "scene_code": scene_code,
    }


def make_test_sample(block_df, weather_lookup, default_weather):
    history_targets = np.log1p(np.clip(block_df[TARGET_COLS].to_numpy(dtype=np.float32), a_min=0.0, a_max=None))
    past_time_features = build_time_features(block_df["时间"])
    past_weather_features = block_df[WEATHER_COLS].to_numpy(dtype=np.float32)
    past_seq = np.concatenate([history_targets, past_time_features, past_weather_features], axis=1).astype(np.float32)

    baseline_raw = block_df[TARGET_COLS].tail(HORIZON).to_numpy(dtype=np.float32)
    target_start_time = block_df["时间"].iloc[-1] + pd.Timedelta(hours=1)
    target_times = pd.date_range(target_start_time, periods=HORIZON, freq="h")
    baseline_log, future_cov = build_future_cov(target_times, baseline_raw, weather_lookup, default_weather)

    static_cont = block_df[STATIC_CONT_COLS].iloc[-1].to_numpy(dtype=np.float32)
    cell_code = int(block_df["cell_code"].iloc[-1]) + 1
    scene_code = int(block_df["scene_code"].iloc[-1]) + 1
    meta_df = pd.DataFrame({"时间": target_times, "小区名称": int(block_df["小区名称"].iloc[-1])})

    return {
        "past_seq": past_seq,
        "future_cov": future_cov,
        "baseline_log": baseline_log.astype(np.float32),
        "static_cont": static_cont.astype(np.float32),
        "cell_code": cell_code,
        "scene_code": scene_code,
        "meta_df": meta_df,
    }


def collect_full_train_samples(train_df, weather_lookup, default_weather):
    samples = []
    for _, cell_df in train_df.groupby("小区名称"):
        cell_df = cell_df.sort_values("时间").reset_index(drop=True)
        max_start = len(cell_df) - WINDOW_SIZE - HORIZON
        if max_start < 0:
            continue
        for start in range(0, max_start + 1, 24):
            block_df = cell_df.iloc[start : start + WINDOW_SIZE].copy()
            target_df = cell_df.iloc[start + WINDOW_SIZE : start + WINDOW_SIZE + HORIZON].copy()
            samples.append(make_train_sample(block_df, target_df, weather_lookup, default_weather))
    return samples


def collect_test_samples(test_df, weather_lookup, default_weather):
    samples = []
    meta_parts = []
    for start in range(0, len(test_df), WINDOW_SIZE):
        block_df = test_df.iloc[start : start + WINDOW_SIZE].copy()
        if len(block_df) != WINDOW_SIZE:
            continue
        sample = make_test_sample(block_df, weather_lookup, default_weather)
        samples.append(sample)
        meta_parts.append(sample["meta_df"])
    meta_df = pd.concat(meta_parts, ignore_index=True)
    return samples, meta_df


class InferenceWindowDataset(Dataset):
    def __init__(self, samples, seq_norm, future_norm, static_norm):
        self.samples = samples
        self.seq_norm = seq_norm
        self.future_norm = future_norm
        self.static_norm = static_norm

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        return {
            "past_seq": torch.from_numpy(self.seq_norm.transform(sample["past_seq"])),
            "future_cov": torch.from_numpy(self.future_norm.transform(sample["future_cov"])),
            "baseline_log": torch.from_numpy(sample["baseline_log"]),
            "static_cont": torch.from_numpy(self.static_norm.transform(sample["static_cont"])),
            "cell_code": torch.tensor(sample["cell_code"], dtype=torch.long),
            "scene_code": torch.tensor(sample["scene_code"], dtype=torch.long),
        }


def train_full_model(model, train_loader, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.SmoothL1Loss(beta=0.2)

    for epoch in range(1, LSTM_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_count = 0
        epoch_start = time.time()

        for batch in train_loader:
            batch = to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(
                batch["past_seq"],
                batch["future_cov"],
                batch["static_cont"],
                batch["cell_code"],
                batch["scene_code"],
            )
            loss = loss_fn(pred, batch["target"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            batch_size = batch["past_seq"].size(0)
            total_loss += loss.item() * batch_size
            total_count += batch_size

        elapsed = time.time() - epoch_start
        print(
            f"epoch={epoch:02d} loss={total_loss / max(total_count, 1):.5f} time={elapsed:.1f}s",
            flush=True,
        )


def predict_test(model, test_loader, device, target_norm):
    model.eval()
    prediction_parts = []

    with torch.no_grad():
        for batch in test_loader:
            batch = to_device(batch, device)
            pred_norm = model(
                batch["past_seq"],
                batch["future_cov"],
                batch["static_cont"],
                batch["cell_code"],
                batch["scene_code"],
            )
            pred_residual = target_norm.inverse_transform(pred_norm.detach().cpu().numpy())
            baseline_log = batch["baseline_log"].detach().cpu().numpy()
            pred_log = pred_residual + baseline_log
            prediction_parts.append(np.expm1(pred_log).clip(min=0.0))

    pred_array = np.concatenate(prediction_parts, axis=0).reshape(-1, len(TARGET_COLS))
    return {col: pred_array[:, idx] for idx, col in enumerate(TARGET_COLS)}


def main():
    set_seed(SEED)
    train_device = torch.device(TRAIN_DEVICE)
    infer_device = torch.device(INFER_DEVICE)
    print(f"train_device={train_device} infer_device={infer_device}", flush=True)

    train_df, test_df, weather_lookup, default_weather = load_prepared_data()
    train_samples = collect_full_train_samples(train_df, weather_lookup, default_weather)
    test_samples, meta_df = collect_test_samples(test_df, weather_lookup, default_weather)

    print(
        f"train_windows={len(train_samples)} test_windows={len(test_samples)} output_rows={len(meta_df)}",
        flush=True,
    )

    seq_norm = fit_normalizer_from_samples(train_samples, "past_seq")
    future_norm = fit_normalizer_from_samples(train_samples, "future_cov")
    target_norm = fit_normalizer_from_samples(train_samples, "target_residual")
    static_norm = fit_normalizer_from_samples(train_samples, "static_cont")

    train_dataset = SequenceWindowDataset(train_samples, seq_norm, future_norm, target_norm, static_norm)
    test_dataset = InferenceWindowDataset(test_samples, seq_norm, future_norm, static_norm)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    num_cells = int(max(train_df["cell_code"].max(), test_df["cell_code"].max())) + 2
    num_scenes = int(max(train_df["scene_code"].max(), test_df["scene_code"].max())) + 2
    past_dim = train_samples[0]["past_seq"].shape[1]
    future_dim = train_samples[0]["future_cov"].shape[1]
    static_dim = train_samples[0]["static_cont"].shape[0]

    model = Seq2SeqLSTM(
        past_dim=past_dim,
        future_dim=future_dim,
        static_dim=static_dim,
        num_cells=num_cells,
        num_scenes=num_scenes,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
    ).to(train_device)

    print("training full model...", flush=True)
    train_full_model(model, train_loader, train_device)

    print("running test inference...", flush=True)
    model = model.to(infer_device)
    predictions = predict_test(model, test_loader, infer_device, target_norm)
    results_df = build_prediction_df(meta_df, predictions)
    results_df.to_csv("results.csv", index=False, encoding="utf-8-sig")
    results_df.to_csv("lstm_results.csv", index=False, encoding="utf-8-sig")

    with open("lstm_submission_summary.txt", "w", encoding="utf-8") as f:
        f.write(f"train_device={train_device}\n")
        f.write(f"infer_device={infer_device}\n")
        f.write(f"seed={SEED}\n")
        f.write(f"epochs={LSTM_EPOCHS}\n")
        f.write(f"train_windows={len(train_samples)}\n")
        f.write(f"test_windows={len(test_samples)}\n")
        f.write(f"output_rows={len(results_df)}\n")
        f.write("warning=official_python_runtime_allows_only_numpy_so_this_torch_script_is_local_only\n")

    print(results_df.head(5).to_string(index=False), flush=True)
    print(f"saved results.csv with {len(results_df)} rows", flush=True)


if __name__ == "__main__":
    main()
