"""Local PyTorch LSTM validation script.

Random seed for reproducibility: 42 by default via the SEED environment variable.
"""

import copy
import os
import random
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from baseline_submit import HORIZON, TARGET_COLS, TRAIN_STEP, WINDOW_SIZE, load_prepared_data, score_mape_auc

MAX_VALIDATE_CELLS = int(os.getenv("MAX_VALIDATE_CELLS", "0"))
LSTM_EPOCHS = int(os.getenv("LSTM_EPOCHS", "12"))
BATCH_SIZE = int(os.getenv("LSTM_BATCH_SIZE", "128"))
HIDDEN_SIZE = int(os.getenv("LSTM_HIDDEN_SIZE", "128"))
NUM_LAYERS = int(os.getenv("LSTM_NUM_LAYERS", "2"))
LEARNING_RATE = float(os.getenv("LSTM_LR", "0.001"))
WEIGHT_DECAY = float(os.getenv("LSTM_WEIGHT_DECAY", "0.0001"))
PATIENCE = int(os.getenv("LSTM_PATIENCE", "4"))
SEED = int(os.getenv("LSTM_SEED", "42"))

WEATHER_COLS = [
    "天气编码",
    "最高温度",
    "最低温度",
    "平均温度",
    "相对湿度",
    "绝对湿度",
    "降水量",
    "风速",
    "最大风速",
]

STATIC_CONT_COLS = [
    "方位角",
    "横坐标（KM）",
    "纵坐标（KM）",
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_time_features(time_series):
    hours = time_series.dt.hour.to_numpy(dtype=np.float32)
    weekdays = time_series.dt.weekday.to_numpy(dtype=np.float32)
    months = time_series.dt.month.to_numpy(dtype=np.float32)
    return np.column_stack(
        [
            np.sin(2 * np.pi * hours / 24.0),
            np.cos(2 * np.pi * hours / 24.0),
            np.sin(2 * np.pi * weekdays / 7.0),
            np.cos(2 * np.pi * weekdays / 7.0),
            (weekdays >= 5).astype(np.float32),
            np.sin(2 * np.pi * (months - 1.0) / 12.0),
            np.cos(2 * np.pi * (months - 1.0) / 12.0),
        ]
    ).astype(np.float32)


def make_sample(block_df, target_df):
    history_targets = np.log1p(np.clip(block_df[TARGET_COLS].to_numpy(dtype=np.float32), a_min=0.0, a_max=None))
    past_time_features = build_time_features(block_df["时间"])
    past_weather_features = block_df[WEATHER_COLS].to_numpy(dtype=np.float32)
    past_seq = np.concatenate([history_targets, past_time_features, past_weather_features], axis=1).astype(np.float32)

    baseline_raw = block_df[TARGET_COLS].tail(HORIZON).to_numpy(dtype=np.float32)
    baseline_log = np.log1p(np.clip(baseline_raw, a_min=0.0, a_max=None))

    future_time_features = build_time_features(target_df["时间"])
    future_weather_features = target_df[WEATHER_COLS].to_numpy(dtype=np.float32)
    future_cov = np.concatenate([baseline_log, future_time_features, future_weather_features], axis=1).astype(np.float32)

    target_raw = target_df[TARGET_COLS].to_numpy(dtype=np.float32)
    target_log = np.log1p(np.clip(target_raw, a_min=0.0, a_max=None))
    target_residual = (target_log - baseline_log).astype(np.float32)

    static_cont = block_df[STATIC_CONT_COLS].iloc[-1].to_numpy(dtype=np.float32)
    cell_code = int(block_df["cell_code"].iloc[-1]) + 1
    scene_code = int(block_df["scene_code"].iloc[-1]) + 1
    meta_df = target_df[["时间", "小区名称"] + TARGET_COLS].reset_index(drop=True).copy()

    return {
        "past_seq": past_seq,
        "future_cov": future_cov,
        "target_residual": target_residual,
        "baseline_log": baseline_log.astype(np.float32),
        "baseline_raw": baseline_raw.astype(np.float32),
        "target_raw": target_raw.astype(np.float32),
        "static_cont": static_cont.astype(np.float32),
        "cell_code": cell_code,
        "scene_code": scene_code,
        "meta_df": meta_df,
    }


def collect_train_valid_samples(train_df):
    train_samples = []
    valid_samples = []

    for _, cell_df in train_df.groupby("小区名称"):
        cell_df = cell_df.sort_values("时间").reset_index(drop=True)
        max_start = len(cell_df) - WINDOW_SIZE - HORIZON
        if max_start < 0:
            continue

        starts = list(range(0, max_start + 1, TRAIN_STEP))
        train_starts = starts[:-1]

        for start in train_starts:
            block_df = cell_df.iloc[start : start + WINDOW_SIZE].copy()
            target_df = cell_df.iloc[start + WINDOW_SIZE : start + WINDOW_SIZE + HORIZON].copy()
            train_samples.append(make_sample(block_df, target_df))

        valid_start = starts[-1]
        block_df = cell_df.iloc[valid_start : valid_start + WINDOW_SIZE].copy()
        target_df = cell_df.iloc[valid_start + WINDOW_SIZE : valid_start + WINDOW_SIZE + HORIZON].copy()
        valid_samples.append(make_sample(block_df, target_df))

    return train_samples, valid_samples


@dataclass
class Normalizer:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, array):
        return ((array - self.mean) / self.std).astype(np.float32)

    def inverse_transform(self, array):
        return (array * self.std + self.mean).astype(np.float32)


def fit_normalizer_from_samples(samples, key):
    merged = np.concatenate([sample[key].reshape(-1, sample[key].shape[-1]) for sample in samples], axis=0)
    mean = merged.mean(axis=0).astype(np.float32)
    std = merged.std(axis=0).astype(np.float32)
    std[std < 1e-6] = 1.0
    return Normalizer(mean=mean, std=std)


class SequenceWindowDataset(Dataset):
    def __init__(self, samples, seq_norm, future_norm, target_norm, static_norm):
        self.samples = samples
        self.seq_norm = seq_norm
        self.future_norm = future_norm
        self.target_norm = target_norm
        self.static_norm = static_norm

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        return {
            "past_seq": torch.from_numpy(self.seq_norm.transform(sample["past_seq"])),
            "future_cov": torch.from_numpy(self.future_norm.transform(sample["future_cov"])),
            "target": torch.from_numpy(self.target_norm.transform(sample["target_residual"])),
            "baseline_log": torch.from_numpy(sample["baseline_log"]),
            "static_cont": torch.from_numpy(self.static_norm.transform(sample["static_cont"])),
            "cell_code": torch.tensor(sample["cell_code"], dtype=torch.long),
            "scene_code": torch.tensor(sample["scene_code"], dtype=torch.long),
        }


class Seq2SeqLSTM(nn.Module):
    def __init__(self, past_dim, future_dim, static_dim, num_cells, num_scenes, hidden_size, num_layers):
        super().__init__()
        cell_emb_dim = min(32, max(8, int(np.ceil(num_cells ** 0.25)) * 4))
        scene_emb_dim = 8
        dropout = 0.1 if num_layers > 1 else 0.0

        self.cell_embedding = nn.Embedding(num_cells + 1, cell_emb_dim)
        self.scene_embedding = nn.Embedding(num_scenes + 1, scene_emb_dim)

        self.encoder = nn.LSTM(
            input_size=past_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )
        self.static_proj = nn.Sequential(
            nn.Linear(static_dim + cell_emb_dim + scene_emb_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.decoder = nn.LSTM(
            input_size=future_dim + hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )
        self.output_head = nn.Sequential(
            nn.Linear(hidden_size + future_dim + hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, len(TARGET_COLS)),
        )

    def forward(self, past_seq, future_cov, static_cont, cell_code, scene_code):
        _, (hidden_state, cell_state) = self.encoder(past_seq)
        static_context = self.static_proj(
            torch.cat(
                [
                    static_cont,
                    self.cell_embedding(cell_code),
                    self.scene_embedding(scene_code),
                ],
                dim=1,
            )
        )
        static_context = static_context.unsqueeze(1).expand(-1, future_cov.size(1), -1)
        decoder_input = torch.cat([future_cov, static_context], dim=-1)
        decoder_output, _ = self.decoder(decoder_input, (hidden_state, cell_state))
        fused = torch.cat([decoder_output, decoder_input], dim=-1)
        return self.output_head(fused)


def to_device(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


def evaluate_model(model, data_loader, device, target_norm, valid_meta_df):
    model.eval()
    prediction_parts = []
    target_parts = []
    with torch.no_grad():
        for batch in data_loader:
            batch = to_device(batch, device)
            pred_norm = model(
                batch["past_seq"],
                batch["future_cov"],
                batch["static_cont"],
                batch["cell_code"],
                batch["scene_code"],
            )
            pred_residual = target_norm.inverse_transform(pred_norm.detach().cpu().numpy())
            target_residual = target_norm.inverse_transform(batch["target"].detach().cpu().numpy())
            baseline_log = batch["baseline_log"].detach().cpu().numpy()

            pred_log = pred_residual + baseline_log
            target_log = target_residual + baseline_log

            prediction_parts.append(np.expm1(pred_log).clip(min=0.0))
            target_parts.append(np.expm1(target_log).clip(min=0.0))

    pred_array = np.concatenate(prediction_parts, axis=0).reshape(-1, len(TARGET_COLS))
    target_array = np.concatenate(target_parts, axis=0).reshape(-1, len(TARGET_COLS))
    pred_df = pd.DataFrame(pred_array, columns=TARGET_COLS)
    true_df = valid_meta_df.copy()
    true_df[TARGET_COLS] = target_array
    score_info = score_mape_auc(true_df, pred_df)
    return score_info, pred_df


def build_valid_reference(valid_samples):
    valid_meta_df = pd.concat([sample["meta_df"] for sample in valid_samples], ignore_index=True)
    naive_df = pd.DataFrame(
        np.concatenate([sample["baseline_raw"] for sample in valid_samples], axis=0),
        columns=TARGET_COLS,
    )
    true_df = valid_meta_df.copy()
    true_df[TARGET_COLS] = np.concatenate([sample["target_raw"] for sample in valid_samples], axis=0)
    return valid_meta_df, true_df, naive_df


def train_model(model, train_loader, valid_loader, device, target_norm, valid_meta_df):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.SmoothL1Loss(beta=0.2)

    best_state = None
    best_score = -1.0
    best_info = None
    best_pred_df = None
    epochs_without_improve = 0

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

        score_info, pred_df = evaluate_model(model, valid_loader, device, target_norm, valid_meta_df)
        train_loss = total_loss / max(total_count, 1)
        elapsed = time.time() - epoch_start
        print(
            f"epoch={epoch:02d} "
            f"loss={train_loss:.5f} "
            f"score={score_info['score']:.6f} "
            f"mape={score_info['row_mape_mean']:.6f} "
            f"time={elapsed:.1f}s",
            flush=True,
        )

        if score_info["score"] > best_score:
            best_score = score_info["score"]
            best_state = copy.deepcopy(model.state_dict())
            best_info = score_info
            best_pred_df = pred_df
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= PATIENCE:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_info, best_pred_df


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)

    train_df, _, _, _ = load_prepared_data()
    if MAX_VALIDATE_CELLS > 0:
        selected_cells = sorted(train_df["小区名称"].unique().tolist())[:MAX_VALIDATE_CELLS]
        train_df = train_df[train_df["小区名称"].isin(selected_cells)].copy()
    else:
        selected_cells = sorted(train_df["小区名称"].unique().tolist())

    train_samples, valid_samples = collect_train_valid_samples(train_df)
    if not train_samples or not valid_samples:
        raise RuntimeError("No train/validation samples were created for the LSTM experiment.")

    print(
        f"cells={len(selected_cells)} train_windows={len(train_samples)} valid_windows={len(valid_samples)}",
        flush=True,
    )

    seq_norm = fit_normalizer_from_samples(train_samples, "past_seq")
    future_norm = fit_normalizer_from_samples(train_samples, "future_cov")
    target_norm = fit_normalizer_from_samples(train_samples, "target_residual")
    static_norm = fit_normalizer_from_samples(train_samples, "static_cont")

    train_dataset = SequenceWindowDataset(train_samples, seq_norm, future_norm, target_norm, static_norm)
    valid_dataset = SequenceWindowDataset(valid_samples, seq_norm, future_norm, target_norm, static_norm)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    num_cells = int(train_df["cell_code"].max()) + 2
    num_scenes = int(train_df["scene_code"].max()) + 2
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
    ).to(device)

    valid_meta_df, true_df, naive_df = build_valid_reference(valid_samples)
    naive_score = score_mape_auc(true_df, naive_df)
    print(
        f"naive_score={naive_score['score']:.6f} naive_mape={naive_score['row_mape_mean']:.6f}",
        flush=True,
    )

    model, best_info, best_pred_df = train_model(model, train_loader, valid_loader, device, target_norm, valid_meta_df)

    result_df = pd.DataFrame(
        [
            {
                "experiment": "naive_yesterday",
                **naive_score,
            },
            {
                "experiment": "lstm_seq2seq",
                **best_info,
            },
        ]
    )
    result_df.to_csv("lstm_validation_results.csv", index=False)
    best_pred_df.to_csv("lstm_validation_predictions.csv", index=False)

    with open("lstm_validation_summary.txt", "w", encoding="utf-8") as f:
        f.write(f"device={device}\n")
        f.write(
            f"cells={len(selected_cells)}, train_windows={len(train_samples)}, valid_windows={len(valid_samples)}\n"
        )
        for _, row in result_df.iterrows():
            f.write(
                f"{row['experiment']}: score={row['score']:.6f}, "
                f"rows={int(row['valid_rows'])}/{int(row['all_rows'])}, "
                f"mape={row['row_mape_mean']:.6f}\n"
            )

    print(result_df[["experiment", "score", "row_mape_mean"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
