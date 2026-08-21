#!/usr/bin/env python
"""Train and run a structured-only MLP baseline for PolicyGate distillation."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


LOG = logging.getLogger("structured_admission_baseline")
ADMISSIONS = ("admit", "reject", "risk_off")
NUMERIC_FIELDS = (
    "policy_tradable",
    "policy_conviction",
    "sector_return_7d",
    "sector_return_20d",
    "relative_return_7d",
    "relative_return_20d",
    "volatility_20d",
    "drawdown",
    "current_base_exposure",
    "policy_state_before",
    "policy_hard_overlay_before",
    "policy_hard_remaining_before",
    "policy_cash_remaining_before",
    "gate_h",
    "gate_lambda",
    "gate_policy_gain",
    "gate_cap",
)
CATEGORICAL_FIELDS = (
    "policy_direction",
    "policy_expected_horizon",
    "base",
    "sector",
    "current_position_state",
    "vol_regime",
    "gate_market_mode",
    "gate_risk_off_mode",
)


class StructuredAdmissionNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.admission_head = nn.Linear(hidden_dim, len(ADMISSIONS))
        self.target_head = nn.Linear(hidden_dim, 1)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.trunk(features)
        return self.admission_head(hidden), torch.sigmoid(self.target_head(hidden)).squeeze(-1)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def field_value(record: dict[str, Any], field: str) -> Any:
    aliases = {
        "sector": ("sector", "policy_industry"),
        "base": ("base", "base_name"),
        "vol_regime": ("vol_regime", "regime_vol_regime"),
        "drawdown": ("drawdown", "regime_drawdown"),
        "current_base_exposure": ("current_base_exposure", "base_mr"),
    }
    for key in aliases.get(field, (field,)):
        if record.get(key) is not None:
            return record.get(key)
    return None


def build_vocabulary(rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    vocabulary: dict[str, list[str]] = {}
    for field in CATEGORICAL_FIELDS:
        values = {
            str(field_value(row.get("record") or {}, field) or "<MISSING>")
            for row in rows
        }
        vocabulary[field] = ["<UNK>", *sorted(values)]
    return vocabulary


def vectorize(
    rows: list[dict[str, Any]],
    vocabulary: dict[str, list[str]],
    stats: dict[str, list[float]] | None = None,
) -> tuple[torch.Tensor, dict[str, list[float]]]:
    raw_numeric: list[list[float]] = []
    missing_numeric: list[list[float]] = []
    for row in rows:
        record = row.get("record") or {}
        values: list[float] = []
        missing: list[float] = []
        for field in NUMERIC_FIELDS:
            value = finite(field_value(record, field))
            values.append(value if value is not None else 0.0)
            missing.append(float(value is None))
        values.extend(
            (
                float(bool(record.get("policy_already_priced"))),
                float(bool(record.get("above_ma20"))),
            )
        )
        missing.extend((0.0, 0.0))
        raw_numeric.append(values)
        missing_numeric.append(missing)

    numeric = torch.tensor(raw_numeric, dtype=torch.float32)
    if stats is None:
        mean = numeric.mean(dim=0)
        std = numeric.std(dim=0).clamp_min(1e-6)
        stats = {"mean": mean.tolist(), "std": std.tolist()}
    else:
        mean = torch.tensor(stats["mean"], dtype=torch.float32)
        std = torch.tensor(stats["std"], dtype=torch.float32)
    blocks = [(numeric - mean) / std, torch.tensor(missing_numeric, dtype=torch.float32)]

    for field in CATEGORICAL_FIELDS:
        vocab = vocabulary[field]
        index = {value: idx for idx, value in enumerate(vocab)}
        encoded = torch.zeros((len(rows), len(vocab)), dtype=torch.float32)
        for row_index, row in enumerate(rows):
            value = str(field_value(row.get("record") or {}, field) or "<MISSING>")
            encoded[row_index, index.get(value, 0)] = 1.0
        blocks.append(encoded)
    return torch.cat(blocks, dim=1), stats


def targets(rows: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor]:
    classes = []
    exposure = []
    for row in rows:
        label = row["label"]
        classes.append(ADMISSIONS.index(str(label["admission"])))
        exposure.append(float(label["target_exposure"]))
    return torch.tensor(classes, dtype=torch.long), torch.tensor(exposure, dtype=torch.float32)


def sample_id(row: dict[str, Any]) -> str:
    meta = row.get("meta") or {}
    robust = row.get("robustness") or {}
    return str(meta.get("sample_id") or robust.get("sample_id") or "")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def train_model(args: argparse.Namespace, rows: list[dict[str, Any]]) -> dict[str, Any]:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    vocabulary = build_vocabulary(rows)
    features, stats = vectorize(rows, vocabulary)
    classes, exposure = targets(rows)
    counts = Counter(classes.tolist())
    class_weights = torch.tensor(
        [len(rows) / max(1, len(ADMISSIONS) * counts[index]) for index in range(len(ADMISSIONS))],
        dtype=torch.float32,
    )
    dataset = TensorDataset(features, classes, exposure)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
    )
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = StructuredAdmissionNet(features.shape[1], args.hidden_dim, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    classification_loss = nn.CrossEntropyLoss(weight=class_weights.to(device))
    regression_loss = nn.SmoothL1Loss()

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        seen = 0
        for batch_features, batch_classes, batch_exposure in loader:
            batch_features = batch_features.to(device)
            batch_classes = batch_classes.to(device)
            batch_exposure = batch_exposure.to(device)
            logits, predicted_exposure = model(batch_features)
            loss = classification_loss(logits, batch_classes)
            loss += args.target_loss_weight * regression_loss(predicted_exposure, batch_exposure)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_features)
            seen += len(batch_features)
        LOG.info("epoch=%d/%d loss=%.6f", epoch + 1, args.epochs, total_loss / max(1, seen))

    return {
        "state_dict": {key: value.cpu() for key, value in model.state_dict().items()},
        "vocabulary": vocabulary,
        "stats": stats,
        "input_dim": features.shape[1],
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "admissions": ADMISSIONS,
        "numeric_fields": NUMERIC_FIELDS,
        "categorical_fields": CATEGORICAL_FIELDS,
    }


def predict(
    checkpoint: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    batch_size: int,
    device_name: str | None,
) -> list[dict[str, Any]]:
    features, _ = vectorize(rows, checkpoint["vocabulary"], checkpoint["stats"])
    device = torch.device(device_name if device_name else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = StructuredAdmissionNet(
        int(checkpoint["input_dim"]),
        int(checkpoint["hidden_dim"]),
        float(checkpoint["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    outputs: list[dict[str, Any]] = []
    for start in range(0, len(rows), batch_size):
        batch = features[start : start + batch_size].to(device)
        with torch.inference_mode():
            logits, predicted_targets = model(batch)
            probabilities = torch.softmax(logits, dim=-1).cpu()
            predicted_targets = predicted_targets.cpu()
        for offset, (probability, target_tensor) in enumerate(zip(probabilities, predicted_targets)):
            row = rows[start + offset]
            record = row.get("record") or {}
            meta = row.get("meta") or {}
            class_index = int(probability.argmax())
            admission = ADMISSIONS[class_index]
            target = float(target_tensor)
            base = float(record.get("current_base_exposure") or 0.0)
            if admission == "risk_off":
                action = "cash" if target <= 0.05 else "reduce"
            elif admission == "admit":
                action = "increase" if target >= base else "reduce"
            else:
                action = "keep"
            obj = {
                "admission": admission,
                "action": action,
                "confidence": float(probability[class_index]),
                "reason": "Structured-only MLP baseline.",
                "target_exposure": target,
            }
            outputs.append(
                {
                    "sample_id": sample_id(row),
                    "robustness_scenario": meta.get("robustness_scenario"),
                    "robustness_severity": meta.get("robustness_severity"),
                    "date": record.get("date") or meta.get("date"),
                    "sector": record.get("sector") or meta.get("sector"),
                    "ticker": record.get("ticker") or record.get("etf") or meta.get("ticker"),
                    "base": record.get("base") or meta.get("base"),
                    "admission": admission,
                    "action": action,
                    "model_action": action,
                    "confidence": obj["confidence"],
                    "reason": obj["reason"],
                    "model_target_exposure": target,
                    "target_exposure": target,
                    "target_exposure_delta": target - base,
                    "raw_model_output": json.dumps(obj, ensure_ascii=False, separators=(",", ":")),
                    "parse_ok": True,
                    "baseline": "structured_mlp",
                }
            )
    return outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", default=None)
    parser.add_argument("--input", required=True, help="Candidate JSONL to predict.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-output", default=None)
    parser.add_argument("--load-model", default=None)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--target-loss-weight", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--device", default=None)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(levelname)s %(message)s",
    )

    if args.load_model:
        checkpoint = torch.load(args.load_model, map_location="cpu", weights_only=False)
    else:
        if not args.train_file:
            parser.error("--train-file is required unless --load-model is used")
        checkpoint = train_model(args, read_jsonl(Path(args.train_file)))
        model_output = Path(args.model_output or "runs/llm_admission_structured/baseline.pt")
        model_output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, model_output)
        LOG.info("Saved structured baseline to %s", model_output)

    candidates = read_jsonl(Path(args.input))
    predictions = predict(
        checkpoint,
        candidates,
        batch_size=args.batch_size,
        device_name=args.device,
    )
    write_csv(Path(args.output), predictions)
    LOG.info("Wrote %d predictions to %s", len(predictions), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
