#!/usr/bin/env python3
"""Train TCLSF from privacy-safe, precomputed segment feature archives."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from ltci_video.data import SegmentFeatureDataset
from ltci_video.losses import ClassBalancedCrossEntropy
from ltci_video.metrics import classification_metrics
from ltci_video.models import TCLSF


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, help="training NPZ")
    parser.add_argument("--val", type=Path, required=True, help="validation NPZ")
    parser.add_argument("--config", type=Path, default=Path("configs/tclsf.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_dimensions(dataset: SegmentFeatureDataset, model_config: dict) -> None:
    expected = {
        "visual": int(model_config["visual_dim"]),
        "text": int(model_config["text_dim"]),
        "audio": int(model_config["audio_input_dim"]),
    }
    observed = {
        "visual": dataset.visual.shape[1],
        "text": dataset.text.shape[1],
        "audio": dataset.audio.shape[1],
    }
    if observed != expected:
        raise ValueError(f"feature dimensions {observed} do not match config {expected}")


@torch.inference_mode()
def evaluate(
    model: TCLSF,
    dataset: SegmentFeatureDataset,
    *,
    device: torch.device,
    batch_size: int,
) -> dict[str, float]:
    model.eval()
    logits, labels, episodes = [], [], []
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    for batch in loader:
        output = model(
            batch["visual"].to(device),
            batch["text"].to(device),
            batch["audio"].to(device),
            batch["visual_availability"].to(device),
        )
        logits.append(output.cpu())
        labels.append(batch["label"])
        episodes.append(batch["episode_index"])
    return classification_metrics(
        torch.cat(logits),
        torch.cat(labels),
        torch.cat(episodes),
        num_classes=model.num_classes,
    )


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_config = dict(config["model"])
    training_config = dict(config["training"])
    seed = int(training_config["seed"])
    set_seed(seed)

    train_data = SegmentFeatureDataset.from_npz(
        args.train, num_classes=int(model_config["num_classes"])
    )
    val_data = SegmentFeatureDataset.from_npz(
        args.val, num_classes=int(model_config["num_classes"])
    )
    validate_dimensions(train_data, model_config)
    validate_dimensions(val_data, model_config)

    device = torch.device(args.device)
    model = TCLSF(**model_config).to(device)
    criterion = ClassBalancedCrossEntropy(
        train_data.episode_class_counts(), beta=float(training_config["class_balance_beta"])
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_config["learning_rate"]),
        weight_decay=float(training_config["weight_decay"]),
    )
    batch_size = int(training_config["batch_size"])
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, generator=generator)

    best_macro_f1 = -1.0
    best_state = None
    best_epoch = -1
    epochs_without_improvement = 0
    history = []
    for epoch in range(int(training_config["epochs"])):
        model.train()
        losses = []
        for batch in loader:
            logits = model(
                batch["visual"].to(device),
                batch["text"].to(device),
                batch["audio"].to(device),
                batch["visual_availability"].to(device),
            )
            loss = criterion(logits, batch["label"].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        metrics = evaluate(model, val_data, device=device, batch_size=batch_size)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), **metrics}
        history.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)
        if metrics["macro_f1"] > best_macro_f1 + 1e-4:
            best_macro_f1 = metrics["macro_f1"]
            best_epoch = epoch
            best_state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= int(training_config["early_stopping_patience"]):
                break

    if best_state is None:
        raise RuntimeError("training did not produce a checkpoint")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema": "ltci-tclsf-v1",
            "state_dict": best_state,
            "model_config": model_config,
            "best_epoch": best_epoch,
            "best_validation_macro_f1": best_macro_f1,
        },
        args.output / "tclsf.pt",
    )
    (args.output / "history.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in history),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

