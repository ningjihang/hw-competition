"""Local PyTorch Transformer validation script.

Random seed for reproducibility: 42 by default via the TRANSFORMER_SEED
environment variable.
"""

import copy
import math
import os
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from baseline_submit import TARGET_COLS, score_mape_auc
from lstm_validate import (
    HIDDEN_SIZE,
    PATIENCE,
    SequenceWindowDataset,
    build_valid_reference,
    collect_train_valid_samples,
    evaluate_model,
    fit_normalizer_from_samples,
    load_prepared_data,
    set_seed,
    to_device,
)


MAX_VALIDATE_CELLS = int(os.getenv("MAX_VALIDATE_CELLS", "0"))
EPOCHS = int(os.getenv("TRANSFORMER_EPOCHS", "12"))
BATCH_SIZE = int(os.getenv("TRANSFORMER_BATCH_SIZE", "64"))
MODEL_DIM = int(os.getenv("TRANSFORMER_MODEL_DIM", "96"))
NUM_HEADS = int(os.getenv("TRANSFORMER_HEADS", "4"))
ENCODER_LAYERS = int(os.getenv("TRANSFORMER_ENCODER_LAYERS", "2"))
DECODER_LAYERS = int(os.getenv("TRANSFORMER_DECODER_LAYERS", "1"))
LEARNING_RATE = float(os.getenv("TRANSFORMER_LR", "0.0008"))
WEIGHT_DECAY = float(os.getenv("TRANSFORMER_WEIGHT_DECAY", "0.0001"))
SEED = int(os.getenv("TRANSFORMER_SEED", "42"))


class PositionalEncoding(nn.Module):
    def __init__(self, model_dim, max_len=512):
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, model_dim, 2, dtype=torch.float32) * (-math.log(10000.0) / model_dim))
        pe = torch.zeros(max_len, model_dim, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class Seq2SeqTransformer(nn.Module):
    def __init__(self, past_dim, future_dim, static_dim, num_cells, num_scenes, model_dim, num_heads, encoder_layers, decoder_layers):
        super().__init__()
        cell_emb_dim = min(32, max(8, int(np.ceil(num_cells ** 0.25)) * 4))
        scene_emb_dim = 8

        self.cell_embedding = nn.Embedding(num_cells + 1, cell_emb_dim)
        self.scene_embedding = nn.Embedding(num_scenes + 1, scene_emb_dim)

        self.past_proj = nn.Linear(past_dim, model_dim)
        self.future_proj = nn.Linear(future_dim, model_dim)
        self.static_proj = nn.Sequential(
            nn.Linear(static_dim + cell_emb_dim + scene_emb_dim, model_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.past_pos = PositionalEncoding(model_dim, max_len=384)
        self.future_pos = PositionalEncoding(model_dim, max_len=32)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=model_dim * 3,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=model_dim * 3,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=encoder_layers)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=decoder_layers)
        self.output_head = nn.Sequential(
            nn.Linear(model_dim + future_dim + model_dim, model_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(model_dim, len(TARGET_COLS)),
        )

    def forward(self, past_seq, future_cov, static_cont, cell_code, scene_code):
        static_context = self.static_proj(
            torch.cat([static_cont, self.cell_embedding(cell_code), self.scene_embedding(scene_code)], dim=1)
        )
        memory = self.past_pos(self.past_proj(past_seq))
        memory = memory + static_context.unsqueeze(1)
        memory = self.encoder(memory)

        query = self.future_pos(self.future_proj(future_cov))
        query = query + static_context.unsqueeze(1)
        decoded = self.decoder(query, memory)

        static_seq = static_context.unsqueeze(1).expand(-1, future_cov.size(1), -1)
        return self.output_head(torch.cat([decoded, future_cov, static_seq], dim=-1))


def train_model(model, train_loader, valid_loader, device, target_norm, valid_meta_df):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.SmoothL1Loss(beta=0.2)
    best_score = -1.0
    best_state = None
    best_info = None
    best_pred_df = None
    epochs_without_improve = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_count = 0
        start_time = time.time()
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
        print(
            f"epoch={epoch:02d} "
            f"loss={total_loss / max(total_count, 1):.5f} "
            f"score={score_info['score']:.6f} "
            f"mape={score_info['row_mape_mean']:.6f} "
            f"time={time.time() - start_time:.1f}s",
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
    print(f"cells={len(selected_cells)} train_windows={len(train_samples)} valid_windows={len(valid_samples)}", flush=True)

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
    ).to(device)

    valid_meta_df, true_df, naive_df = build_valid_reference(valid_samples)
    naive_score = score_mape_auc(true_df, naive_df)
    print(f"naive_score={naive_score['score']:.6f} naive_mape={naive_score['row_mape_mean']:.6f}", flush=True)

    _, best_info, best_pred_df = train_model(model, train_loader, valid_loader, device, target_norm, valid_meta_df)
    result_df = pd.DataFrame(
        [
            {"experiment": "naive_yesterday", **naive_score},
            {"experiment": "transformer_seq2seq", **best_info},
        ]
    )
    result_df.to_csv("transformer_validation_results.csv", index=False)
    best_pred_df.to_csv("transformer_validation_predictions.csv", index=False)
    with open("transformer_validation_summary.txt", "w", encoding="utf-8") as f:
        f.write(f"device={device}\n")
        f.write(f"cells={len(selected_cells)}, train_windows={len(train_samples)}, valid_windows={len(valid_samples)}\n")
        f.write(f"model_dim={MODEL_DIM}, heads={NUM_HEADS}, encoder_layers={ENCODER_LAYERS}, decoder_layers={DECODER_LAYERS}\n")
        for _, row in result_df.iterrows():
            f.write(
                f"{row['experiment']}: score={row['score']:.6f}, "
                f"rows={int(row['valid_rows'])}/{int(row['all_rows'])}, "
                f"mape={row['row_mape_mean']:.6f}\n"
            )
    print(result_df[["experiment", "score", "row_mape_mean"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
