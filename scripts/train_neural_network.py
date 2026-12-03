"""Relational-inspired multi-branch neural benchmark for Home Credit.

The source tables have already been joined at customer grain. This model keeps
their feature families in separate neural branches, embeds categorical fields,
and combines the branches into a customer risk score. It does not claim to be
a graph/sequence model over raw loan entities.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

BUCKET = os.getenv("R2_BUCKET", "home-credit-risk-data")
TRAIN_KEY = "features/latest/features_train.parquet"
SEED = 42
FAMILIES = {
    "application": (),
    "bureau": ("bureau_", "bureau_balance_"),
    "previous_application": ("previous_",),
    "credit_card": ("credit_card_",),
    "installments": ("installments_",),
    "pos_cash": ("pos_cash_",),
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_s3():
    required = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "R2_ENDPOINT_URL")
    missing = [k for k in required if not os.getenv(k)]
    if missing:
        raise RuntimeError(f"Missing R2 environment variables: {missing}")
    return boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT_URL"], region_name="auto")


def family_for(col: str) -> str:
    for family, prefixes in FAMILIES.items():
        if family == "application":
            continue
        if col.startswith(prefixes):
            return family
    return "application"


class FoldEncoder:
    """Fold-local numeric scaling and categorical vocabularies."""
    def fit_transform(self, x_train: pd.DataFrame, x_other: pd.DataFrame):
        numeric = x_train.select_dtypes(include=["number", "bool"]).columns.tolist()
        categorical = [c for c in x_train.columns if c not in numeric]
        self.numeric_cols = numeric
        self.categorical_cols = categorical
        self.groups = {name: [] for name in FAMILIES}
        self.numeric_arrays = {}
        for col in numeric:
            self.groups[family_for(col)].append(col)
        self.medians, self.means, self.stds = {}, {}, {}
        for family in FAMILIES:
            cols = self.groups[family]
            if not cols:
                continue
            a = x_train[cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32)
            med = np.nanmedian(a, axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            filled = np.where(np.isfinite(a), a, med)
            mean = filled.mean(axis=0)
            std = filled.std(axis=0)
            std = np.where(std < 1e-6, 1.0, std)
            self.medians[family], self.means[family], self.stds[family] = med, mean, std
            self.numeric_arrays[family] = self._numeric_transform(x_other[cols], med, mean, std)

        self.cat_maps, self.cat_sizes = {}, []
        cat_train_codes, cat_other_codes = [], []
        for col in categorical:
            values = x_train[col].astype("string").fillna("__MISSING__").astype(str)
            counts = Counter(values.tolist())
            vocab = {v: i + 1 for i, (v, n) in enumerate(
                (item for item in counts.most_common(5000) if item[1] >= 10)
            )}
            self.cat_maps[col] = vocab
            self.cat_sizes.append(max(2, len(vocab) + 1))
            cat_train_codes.append(values.map(vocab).fillna(0).to_numpy(dtype=np.int64))
            other = x_other[col].astype("string").fillna("__MISSING__").astype(str)
            cat_other_codes.append(other.map(vocab).fillna(0).to_numpy(dtype=np.int64))
        self.cat_train = np.column_stack(cat_train_codes) if cat_train_codes else np.zeros((len(x_train), 0), dtype=np.int64)
        self.cat_other = np.column_stack(cat_other_codes) if cat_other_codes else np.zeros((len(x_other), 0), dtype=np.int64)
        return self

    @staticmethod
    def _numeric_transform(frame, median, mean, std):
        a = frame.replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32)
        missing = ~np.isfinite(a)
        filled = np.where(missing, median, a)
        scaled = np.clip((filled - mean) / std, -20, 20)
        return np.concatenate([scaled, missing.astype(np.float32)], axis=1).astype(np.float32)

    def transform_train(self, x_train):
        arrays = {}
        for family in FAMILIES:
            cols = self.groups[family]
            if cols:
                arrays[family] = self._numeric_transform(
                    x_train[cols], self.medians[family], self.means[family], self.stds[family]
                )
        return arrays


class MultiBranchRiskNet(nn.Module):
    def __init__(self, numeric_dims: dict[str, int], cat_sizes: list[int]):
        super().__init__()
        self.family_names = list(numeric_dims)
        self.numeric_branches = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(dim, 64), nn.ReLU(), nn.Dropout(0.20),
                                nn.Linear(64, 32), nn.ReLU())
            for name, dim in numeric_dims.items()
        })
        self.embeddings = nn.ModuleList([
            nn.Embedding(size, min(16, max(4, int(np.ceil(np.sqrt(size))))))
            for size in cat_sizes
        ])
        cat_dim = sum(e.embedding_dim for e in self.embeddings)
        self.cat_branch = (nn.Sequential(nn.Linear(cat_dim, 64), nn.ReLU(), nn.Dropout(0.20),
                                         nn.Linear(64, 32), nn.ReLU())
                           if cat_dim else None)
        combined = 32 * len(self.numeric_branches) + (32 if self.cat_branch else 0)
        self.head = nn.Sequential(nn.Linear(combined, 64), nn.ReLU(), nn.Dropout(0.25),
                                  nn.Linear(64, 24), nn.ReLU(), nn.Linear(24, 1))

    def forward(self, numeric_list, categorical):
        parts = [self.numeric_branches[name](numeric_list[i])
                 for i, name in enumerate(self.family_names)]
        if self.embeddings:
            embedded = [emb(categorical[:, i]) for i, emb in enumerate(self.embeddings)]
            parts.append(self.cat_branch(torch.cat(embedded, dim=1)))
        return self.head(torch.cat(parts, dim=1)).squeeze(1)


def tensors(numeric, categorical, y):
    num = [torch.from_numpy(a).float() for a in numeric.values()]
    cat = torch.from_numpy(categorical).long()
    target = torch.from_numpy(np.asarray(y, dtype=np.float32))
    return num, cat, target


def predict(model, numeric, categorical, batch_size=4096):
    model.eval()
    output = []
    with torch.no_grad():
        for start in range(0, len(categorical), batch_size):
            end = start + batch_size
            nums = [torch.from_numpy(a[start:end]).float().to(DEVICE) for a in numeric.values()]
            cats = torch.from_numpy(categorical[start:end]).long().to(DEVICE)
            output.extend(torch.sigmoid(model(nums, cats)).cpu().numpy().tolist())
    return np.asarray(output)


def fit_fold(x_dev, y_dev, x_eval, y_eval, seed):
    seed_everything(seed)
    # Inner split is used only for early stopping; outer fold remains untouched.
    fit_idx, stop_idx = train_test_split(
        np.arange(len(x_dev)), test_size=0.15, random_state=seed,
        stratify=y_dev.to_numpy(),
    )
    encoder = FoldEncoder().fit_transform(x_dev.iloc[fit_idx], x_dev.iloc[stop_idx])
    num_fit = encoder.transform_train(x_dev.iloc[fit_idx])
    num_stop = encoder.numeric_arrays
    # Transform outer fold with the exact same fold-local statistics and vocabularies.
    num_eval = {}
    for family, cols in encoder.groups.items():
        if cols:
            num_eval[family] = encoder._numeric_transform(
                x_eval[cols], encoder.medians[family], encoder.means[family], encoder.stds[family]
            )
    cat_fit = encoder.cat_train
    cat_stop = encoder.cat_other
    cat_eval_parts = []
    for col in encoder.categorical_cols:
        values = x_eval[col].astype("string").fillna("__MISSING__").astype(str)
        cat_eval_parts.append(values.map(encoder.cat_maps[col]).fillna(0).to_numpy(dtype=np.int64))
    cat_eval = np.column_stack(cat_eval_parts) if cat_eval_parts else np.zeros((len(x_eval), 0), dtype=np.int64)

    num_fit_t, cat_fit_t, y_fit_t = tensors(num_fit, cat_fit, y_dev.iloc[fit_idx])
    num_stop_t, cat_stop_t, y_stop_t = tensors(num_stop, cat_stop, y_dev.iloc[stop_idx])
    dims = {k: v.shape[1] for k, v in num_fit.items()}
    model = MultiBranchRiskNet(dims, encoder.cat_sizes).to(DEVICE)
    pos = float((y_fit_t == 1).sum())
    neg = float((y_fit_t == 0).sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / max(pos, 1)], device=DEVICE))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    dataset = TensorDataset(*num_fit_t, cat_fit_t, y_fit_t)
    loader = DataLoader(dataset, batch_size=2048, shuffle=True, num_workers=0)
    best_loss, best_state, patience = float("inf"), None, 0
    for epoch in range(1, 31):
        model.train()
        for batch in loader:
            *n_batch, c_batch, y_batch = batch
            n_batch = [t.to(DEVICE) for t in n_batch]
            c_batch, y_batch = c_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(n_batch, c_batch), y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            nums = [t.to(DEVICE) for t in num_stop_t]
            val_loss = float(loss_fn(model(nums, cat_stop_t.to(DEVICE)),
                                     y_stop_t.to(DEVICE)).item())
        if val_loss < best_loss - 1e-4:
            best_loss, patience = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 4:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    probability = predict(model, num_eval, cat_eval)
    return probability, epoch, best_loss


def main():
    s3 = make_s3()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with tempfile.TemporaryDirectory(prefix="hc-neural-") as tmp:
        path = Path(tmp) / "train.parquet"
        s3.head_object(Bucket=BUCKET, Key=TRAIN_KEY)
        s3.download_file(BUCKET, TRAIN_KEY, str(path))
        frame = pd.read_parquet(path)
        if "TARGET" not in frame or "SK_ID_CURR" not in frame:
            raise ValueError("Training data must contain TARGET and SK_ID_CURR.")
        if frame.SK_ID_CURR.duplicated().any():
            raise ValueError("Duplicate SK_ID_CURR values.")
        y = frame.pop("TARGET").astype("int8")
        frame = frame.drop(columns=["SK_ID_CURR"]).replace([np.inf, -np.inf], np.nan)
        # Remove constants using each outer training fold only inside its encoder;
        # retain source feature columns here for consistent family assignment.
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
        fold_results = []
        start_all = time.perf_counter()
        for fold, (tr, va) in enumerate(cv.split(frame, y), start=1):
            started = time.perf_counter()
            probability, epochs, stop_loss = fit_fold(
                frame.iloc[tr], y.iloc[tr], frame.iloc[va], y.iloc[va], SEED + fold
            )
            row = {
                "fold": fold,
                "pr_auc": float(average_precision_score(y.iloc[va], probability)),
                "roc_auc": float(roc_auc_score(y.iloc[va], probability)),
                "brier_score": float(brier_score_loss(y.iloc[va], probability)),
                "epochs_run": int(epochs),
                "best_inner_validation_loss": float(stop_loss),
                "fit_seconds": round(time.perf_counter() - started, 2),
            }
            fold_results.append(row)
            print("NEURAL_FOLD: " + json.dumps(row, sort_keys=True), flush=True)
        summary = {}
        for metric in ("pr_auc", "roc_auc", "brier_score", "fit_seconds"):
            values = np.asarray([r[metric] for r in fold_results], dtype=float)
            summary[f"{metric}_mean"] = float(values.mean())
            summary[f"{metric}_std"] = float(values.std(ddof=1))
        report = {
            "project": "Home Credit Risk Intelligence",
            "experiment": "multi-branch neural network",
            "architecture": "separate customer-level numeric branches for application, bureau, previous application, credit card, instalments and POS/CASH; learned categorical embeddings; shared risk head",
            "relational_scope": "The input is customer-grain aggregated features. This is relational-inspired feature-family modelling, not a graph neural network or raw event-sequence model.",
            "run_id": run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": {"rows": len(frame), "positive_rate": float(y.mean()), "raw_features": len(frame.columns)},
            "validation": {"method": "3-fold stratified CV", "random_state": SEED,
                           "inner_early_stopping_fraction": 0.15,
                           "outer_folds_not_used_for_early_stopping": True},
            "training": {"device": str(DEVICE), "optimizer": "AdamW", "learning_rate": 0.001,
                         "batch_size": 2048, "max_epochs": 30, "early_stopping_patience": 4,
                         "loss": "BCEWithLogitsLoss with fold-local positive-class weighting"},
            "fold_results": fold_results,
            "summary": summary,
            "total_runtime_seconds": round(time.perf_counter() - start_all, 2),
            "limitations": [
                "This is not a graph neural network over SK_ID_PREV/SK_ID_BUREAU entities.",
                "No raw temporal sequence encoder is used; history is summarized at customer grain.",
                "Compare against repeated-CV LightGBM; do not promote based on one split.",
                "Brier score is reported but probabilities are not yet calibrated.",
            ],
            "artifacts": {},
        }
        out = Path(tmp) / "neural_network_report.json"
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        keys = [f"experiments/neural-network/runs/{run_id}/neural_network_report.json",
                "experiments/neural-network/latest/neural_network_report.json"]
        for key in keys:
            s3.upload_file(str(out), BUCKET, key, ExtraArgs={"ContentType": "application/json"})
            if int(s3.head_object(Bucket=BUCKET, Key=key)["ContentLength"]) != out.stat().st_size:
                raise RuntimeError(f"R2 verification failed: {key}")
        print("NEURAL_NETWORK_SUMMARY: " + json.dumps(summary, sort_keys=True), flush=True)
        print(f"NEURAL_NETWORK_SUCCESS: {keys}", flush=True)


if __name__ == "__main__":
    main()
