"""Local PyTorch Transformer submission generator.

Random seed for reproducibility: 42 by default via the TRANSFORMER_SEED
environment variable.
"""

import os
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from baseline_submit import HORIZON, TARGET_COLS, build_prediction_df, load_prepared_data
from lstm_submit import (
    InferenceWindowDataset,
    collect_full_train_samples,
    collect_test_samples,
    predict_test,
)
from lstm_validate import SequenceWindowDataset, fit_normalizer_from_samples, set_seed, to_device
from transformer_validate import (
    DECODER_LAYERS,
    ENCODER_LAYERS,
    MODEL_DIM,
    NUM_HEADS,
    SEED,
    Seq2SeqTransformer,
    WEIGHT_DECAY,
)


EPOCHS = int(os.getenv("TRANSFORMER_EPOCHS", "7"))
BATCH_SIZE = int(os.getenv("TRANSFORMER_BATCH_SIZE", "128"))
LEARNING_RATE = float(os.getenv("TRANSFORMER_LR", "0.0008"))
TRAIN_DEVICE = os.getenv("TRANSFORMER_TRAIN_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
INFER_DEVICE = os.getenv("TRANSFORMER_INFER_DEVICE", "cpu")


def train_full_model(model, train_loader, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.SmoothL1Loss(beta=0.2)

    for epoch in range(1, EPOCHS + 1):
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

        print(
            f"epoch={epoch:02d} loss={total_loss / max(total_count, 1):.5f} "
            f"time={time.time() - epoch_start:.1f}s",
            flush=True,
        )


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

    model = Seq2SeqTransformer(
        past_dim=past_dim,
        future_dim=future_dim,
        static_dim=static_dim,
        num_cells=num_cells,
        num_scenes=num_scenes,
        model_dim=MODEL_DIM,
        num_heads=NUM_HEADS,
        encoder_layers=ENCODER_LAYERS,
        decoder_layers=DECODER_LAYERS,
    ).to(train_device)

    print("training full transformer model...", flush=True)
    train_full_model(model, train_loader, train_device)

    print("running test inference...", flush=True)
    model = model.to(infer_device)
    predictions = predict_test(model, test_loader, infer_device, target_norm)
    results_df = build_prediction_df(meta_df, predictions)
    results_df.to_csv("transformer_results.csv", index=False, encoding="utf-8-sig")

    with open("transformer_submission_summary.txt", "w", encoding="utf-8") as f:
        f.write(f"train_device={train_device}\n")
        f.write(f"infer_device={infer_device}\n")
        f.write(f"seed={SEED}\n")
        f.write(f"epochs={EPOCHS}\n")
        f.write(f"train_windows={len(train_samples)}\n")
        f.write(f"test_windows={len(test_samples)}\n")
        f.write(f"output_rows={len(results_df)}\n")
        f.write("warning=official_python_runtime_allows_only_numpy_so_this_torch_script_is_local_only\n")

    print(results_df.head(5).to_string(index=False), flush=True)
    print(f"saved transformer_results.csv with {len(results_df)} rows", flush=True)


if __name__ == "__main__":
    main()
