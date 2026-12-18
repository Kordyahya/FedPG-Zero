"""
FedPG-Zero: Zero-Data Precision-Gated Federated Anomaly Detection for IoT Networks

Author: Yahya Kord Tamandani
Affiliation: Department of Computer Science, University of Sistan and Baluchestan,
             Zahedan, Iran

Reference implementation for reproducing FedPG-Zero on the 10-gateway N-BaIoT
benchmark (Low and High non-IID splits from https://github.com/dino-chiio/fedmse).
"""

import argparse
import copy
import glob
import json
import math
import os
import random
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Dataset loading & one-round federated standardization (Fed-Scaler)
# ---------------------------------------------------------------------------

def prepare_fedmse_repo(data_root: str) -> str:
    """Clone and unpack the public N-BaIoT gateway splits if not already present."""
    extract_dir = os.path.join(data_root, "Data", "extracted")
    if len(glob.glob(os.path.join(extract_dir, "**", "*.csv"), recursive=True)) >= 10:
        return extract_dir

    if not os.path.exists(data_root):
        print(f"Cloning official benchmark splits into {data_root}...")
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/dino-chiio/fedmse.git", data_root],
            check=True,
        )

    os.makedirs(extract_dir, exist_ok=True)
    zip_main = os.path.join(data_root, "Data", "Prepared_dataset.zip")
    z01_part = os.path.join(data_root, "Data", "Prepared_dataset.z01")
    merged = os.path.join(data_root, "Data", "merged.zip")

    if os.path.exists(z01_part) and not os.path.exists(merged):
        subprocess.run(["zip", "-q", "-s", "0", zip_main, "--out", merged], check=False)

    archive = merged if os.path.exists(merged) else zip_main
    subprocess.run(["unzip", "-q", "-o", archive, "-d", extract_dir], check=False)
    return extract_dir


def find_scenario_dir(search_root: str, scenario: str, num_gateways: int = 10) -> str:
    # Direct path passed by user (contains Client-1/normal directly)
    if os.path.isdir(os.path.join(search_root, "Client-1", "normal")):
        return search_root

    candidates = []
    for root, dirs, _ in os.walk(search_root):
        if "Client-1" in dirs and os.path.isdir(os.path.join(root, "Client-1", "normal")):
            n_clients = sum(1 for d in dirs if re.match(r"^Client-\d+$", d))
            if n_clients == num_gateways:
                candidates.append(root)

    if scenario == "high_non_iid":
        matches = [p for p in candidates if "non" in os.path.basename(p).lower()]
    else:
        matches = [p for p in candidates if "non" not in os.path.basename(p).lower()]

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one folder for scenario='{scenario}' under '{search_root}', found: {matches}"
        )
    return matches[0]


def read_numeric_csv_folder(folder: str) -> np.ndarray:
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    if not files:
        return np.empty((0, 0), dtype=np.float64)

    non_feature_cols = {"label", "class", "target", "y", "attack", "device", "device_id", "type"}
    chunks = []
    for fp in files:
        df = pd.read_csv(fp)
        cols = [
            c for c in df.columns
            if c.strip().lower() not in non_feature_cols and not c.strip().lower().startswith("unnamed")
        ]
        df = df[cols].apply(pd.to_numeric, errors="coerce")
        df = df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        chunks.append(df.values.astype(np.float64))
    return np.vstack(chunks)


def load_raw_gateways(scenario_dir: str, num_gateways: int = 10) -> list[dict]:
    gateways = []
    for cid in range(1, num_gateways + 1):
        cdir = os.path.join(scenario_dir, f"Client-{cid}")
        gateways.append({
            "id": cid,
            "normal": read_numeric_csv_folder(os.path.join(cdir, "normal")),
            "abnormal": read_numeric_csv_folder(os.path.join(cdir, "abnormal")),
            "test_normal": read_numeric_csv_folder(os.path.join(cdir, "test_normal")),
        })
    return gateways


def fed_scaler_moments(train_arrays: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """
    One-round federated standardization via Chan's parallel variance merge.
    Each gateway contributes only (n_k, mean_k, M2_k) in float64 -- no raw flows
    are transferred, and two-pass local centering avoids float32 cancellation on
    large-mean traffic counters.
    """
    total_n = 0
    global_mu = None
    global_m2 = None

    for arr in train_arrays:
        n_k = len(arr)
        mu_k = arr.mean(axis=0)
        m2_k = ((arr - mu_k) ** 2).sum(axis=0)

        if total_n == 0:
            total_n, global_mu, global_m2 = n_k, mu_k, m2_k
        else:
            delta = mu_k - global_mu
            new_n = total_n + n_k
            global_mu = global_mu + delta * (n_k / new_n)
            global_m2 = global_m2 + m2_k + (delta ** 2) * (total_n * n_k / new_n)
            total_n = new_n

    global_std = np.sqrt(np.maximum(global_m2 / max(total_n, 1), 0.0))
    global_std[global_std < 1e-8] = 1.0
    return global_mu, global_std


def build_gateway_splits(
    raw_gateways: list[dict],
    seed: int,
    budget_pct: int,
    device: torch.device,
) -> list[dict]:
    """
    Partition each gateway's normal traffic without any server-side validation pool:
      - budget_pct=40: 40% local train, 10% local val, 10% extra test_normal (40% unused)
      - budget_pct=80: 80% reclaimed local train, 10% local val, 10% extra test_normal
    """
    rng = np.random.default_rng(seed)
    splits = []

    for gw in raw_gateways:
        x_norm = gw["normal"][rng.permutation(len(gw["normal"]))]
        n = len(x_norm)
        i1 = max(12, int(0.40 * n))
        i2 = max(i1 + 4, int(0.50 * n))
        i3 = max(i2 + 4, int(0.90 * n))

        x_tr40, x_val10, x_reclaim40, x_te10 = x_norm[:i1], x_norm[i1:i2], x_norm[i2:i3], x_norm[i3:]
        x_tr = x_tr40 if budget_pct == 40 else np.vstack([x_tr40, x_reclaim40])

        norm_test_parts = [p for p in (gw["test_normal"], x_te10) if len(p) > 0]
        x_te_norm = np.vstack(norm_test_parts)
        x_te_abn = gw["abnormal"]

        splits.append({
            "id": gw["id"],
            "tr": x_tr,
            "val": x_val10,
            "te_x": np.vstack([x_te_norm, x_te_abn]),
            "te_y": np.concatenate([
                np.zeros(len(x_te_norm), dtype=np.int64),
                np.ones(len(x_te_abn), dtype=np.int64),
            ]),
        })

    # Fit Fed-Scaler strictly on training partitions
    mu, std = fed_scaler_moments([s["tr"] for s in splits])

    def standardize(arr: np.ndarray) -> torch.Tensor:
        z = (arr - mu) / std
        z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return torch.tensor(z, dtype=torch.float32, device=device)

    return [
        {
            "id": s["id"],
            "train": standardize(s["tr"]),
            "val": standardize(s["val"]),
            "test_x": standardize(s["te_x"]),
            "test_y": s["te_y"],
        }
        for s in splits
    ]


# ---------------------------------------------------------------------------
# Model: Self-Paced Log-Barrier Precision-Gated Shrinkage Autoencoder (PG-SAE)
# ---------------------------------------------------------------------------

class PGSAE(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 50,
        latent_dim: int = 12,
        s_min: float = -2.5,
        s_max: float = 2.5,
    ):
        super().__init__()
        self.s_min = s_min
        self.s_max = s_max

        self.enc1 = nn.Linear(input_dim, hidden_dim)
        self.enc2 = nn.Linear(hidden_dim, latent_dim)
        self.gate = nn.Linear(hidden_dim, latent_dim)
        self.dec1 = nn.Linear(latent_dim, hidden_dim)
        self.dec2 = nn.Linear(hidden_dim, input_dim)

        self._init_weights()

    def _init_weights(self) -> None:
        for layer in (self.enc1, self.enc2, self.dec1, self.dec2):
            bound = 1.0 / math.sqrt(layer.in_features)
            nn.init.uniform_(layer.weight, -bound, bound)
            nn.init.zeros_(layer.bias)

        # Start with zero gate weights so early epochs behave like balanced shrinkage
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Pruned edge inference path (decoder and gate head are not used)."""
        u = F.relu(self.enc1(x))
        return self.enc2(u)

    def forward(self, x: torch.Tensor):
        u = F.relu(self.enc1(x))
        h = self.enc2(u)
        s = self.s_min + (self.s_max - self.s_min) * torch.sigmoid(self.gate(u))
        p = torch.exp(-s)
        x_hat = self.dec2(F.relu(self.dec1(h)))
        return x_hat, h, p, s

    def loss_fn(self, x: torch.Tensor, shrink_lambda: float = 10.0, gamma: float = 0.15):
        x_hat, h, p, s = self.forward(x)
        rec_mse = ((x - x_hat) ** 2).mean(dim=-1).mean()
        weighted_norm = torch.sqrt((p * (h ** 2)).sum(dim=-1) + 1e-8)
        log_barrier = gamma * (s - self.s_min).mean(dim=-1)
        total = rec_mse + shrink_lambda * (weighted_norm + log_barrier).mean()
        return total, rec_mse, s

    def export_pruned_encoder_state(self) -> dict:
        """Drop decoder and precision gate parameters for zero-overhead deployment."""
        return {
            k: v.detach().cpu()
            for k, v in self.state_dict().items()
            if k.startswith("enc1.") or k.startswith("enc2.")
        }


# ---------------------------------------------------------------------------
# Local training, PrecAvg aggregation & Split Conformal evaluation
# ---------------------------------------------------------------------------

def train_local_gateway(
    global_model: PGSAE,
    gateway: dict,
    local_epochs: int,
    batch_size: int,
    lr: float,
    shrink_lambda: float,
    gamma: float,
    local_patience: int,
    rng_gen: torch.Generator,
) -> tuple[dict, torch.Tensor]:
    model = copy.deepcopy(global_model)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    x_train = gateway["train"]
    x_val = gateway["val"]
    n_train = x_train.size(0)

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0

    for _ in range(local_epochs):
        model.train()
        perm = torch.randperm(n_train, generator=rng_gen, device=x_train.device)
        for start in range(0, n_train, batch_size):
            batch = x_train[perm[start : start + batch_size]]
            optimizer.zero_grad(set_to_none=True)
            loss, _, _ = model.loss_fn(batch, shrink_lambda=shrink_lambda, gamma=gamma)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss, _, _ = model.loss_fn(x_val, shrink_lambda=shrink_lambda, gamma=gamma)
            val_scalar = float(val_loss.item())

        if val_scalar < best_val - 1e-6:
            best_val = val_scalar
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= local_patience:
                break

    # Compute the m-dimensional precision profile on gateway-local validation data (48 B for m=12)
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        _, _, _, s_val = model(x_val)
        s_profile = s_val.mean(dim=0)

    return best_state, s_profile


@torch.no_grad()
def aggregate_prec_avg(
    global_state: dict,
    local_states: list[dict],
    s_profiles: list[torch.Tensor],
    tau_prec: float = 2.0,
) -> dict:
    """
    Zero-data median-consensus aggregation (PrecAvg): combines directional update
    alignment with precision-profile proximity to downweight drifted gateways.
    """
    k_clients = len(local_states)
    keys = list(global_state.keys())

    deltas = torch.stack([
        torch.cat([(st[k] - global_state[k]).reshape(-1) for k in keys])
        for st in local_states
    ])
    delta_med = torch.median(deltas, dim=0).values
    cos_align = F.cosine_similarity(deltas, delta_med.unsqueeze(0), dim=1).clamp(min=0.0)

    s_mat = torch.stack(s_profiles)
    s_med = torch.median(s_mat, dim=0).values
    d_prec = torch.linalg.vector_norm(s_mat - s_med.unsqueeze(0), dim=1) / math.sqrt(s_mat.size(1))

    raw_w = cos_align * torch.exp(-tau_prec * d_prec)
    if float(raw_w.sum().item()) <= 1e-12:
        weights = torch.full((k_clients,), 1.0 / k_clients, device=raw_w.device)
    else:
        weights = raw_w / raw_w.sum()

    merged = {}
    for k in keys:
        stacked = torch.stack([st[k] for st in local_states], dim=0)
        view_shape = [k_clients] + [1] * (stacked.ndim - 1)
        merged[k] = (stacked * weights.view(*view_shape)).sum(dim=0)
    return merged


@torch.no_grad()
def client_local_median_val_loss(
    model: PGSAE,
    gateways: list[dict],
    shrink_lambda: float,
    gamma: float,
) -> float:
    """Global early-stopping signal: median of 1-float local validation losses (no raw flows)."""
    model.eval()
    losses = []
    for gw in gateways:
        val_loss, _, _ = model.loss_fn(gw["val"], shrink_lambda=shrink_lambda, gamma=gamma)
        losses.append(float(val_loss.item()))
    return float(np.median(losses))


@torch.no_grad()
def evaluate_edge_conformal(
    model: PGSAE,
    gateways: list[dict],
    alpha: float = 0.05,
) -> dict:
    """
    Pruned edge evaluation using encoder-only latent centroid scores and static
    gateway-local Split Conformal thresholding.
    """
    model.eval()
    per_gw = []

    for gw in gateways:
        h_tr = model.encode(gw["train"]).cpu().numpy()
        h_va = model.encode(gw["val"]).cpu().numpy()
        h_te = model.encode(gw["test_x"]).cpu().numpy()
        y_te = gw["test_y"]

        mu = h_tr.mean(axis=0, keepdims=True)
        std = np.maximum(h_tr.std(axis=0, keepdims=True), 1e-4)

        s_val = np.sqrt(np.sum(((h_va - mu) / std) ** 2, axis=1) + 1e-12)
        s_te = np.sqrt(np.sum(((h_te - mu) / std) ** 2, axis=1) + 1e-12)

        # Finite-sample split conformal quantile on held-out local benign traffic
        n_cal = len(s_val)
        order_idx = int(math.ceil((n_cal + 1) * (1.0 - alpha)))
        if order_idx > n_cal:
            tau = float("inf")
        else:
            tau = float(np.partition(s_val, order_idx - 1)[order_idx - 1])

        y_pred = (s_te > tau).astype(np.int64)
        benign_mask = (y_te == 0)

        per_gw.append({
            "gateway_id": int(gw["id"]),
            "roc_auc": round(float(roc_auc_score(y_te, s_te) * 100.0), 4),
            "pr_auc": round(float(average_precision_score(y_te, s_te) * 100.0), 4),
            "f1": round(float(f1_score(y_te, y_pred, zero_division=0) * 100.0), 4),
            "tpr": round(float(recall_score(y_te, y_pred, zero_division=0) * 100.0), 4),
            "precision": round(float(precision_score(y_te, y_pred, zero_division=0) * 100.0), 4),
            "fpr": round(float((y_pred[benign_mask] == 1).mean() * 100.0), 4),
            "tau": None if math.isinf(tau) else round(tau, 6),
        })

    aucs = [g["roc_auc"] for g in per_gw]
    return {
        "mean_auc": round(float(np.mean(aucs)), 4),
        "worst_gw_auc": round(float(np.min(aucs)), 4),
        "mean_pr_auc": round(float(np.mean([g["pr_auc"] for g in per_gw])), 4),
        "mean_f1": round(float(np.mean([g["f1"] for g in per_gw])), 4),
        "mean_tpr": round(float(np.mean([g["tpr"] for g in per_gw])), 4),
        "mean_fpr": round(float(np.mean([g["fpr"] for g in per_gw])), 4),
        "per_gateway": per_gw,
    }


# ---------------------------------------------------------------------------
# End-to-end training loop for one seed
# ---------------------------------------------------------------------------

def run_fedpg_zero(
    raw_gateways: list[dict],
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict, PGSAE]:
    t0 = time.time()
    set_seed(seed)

    gateways = build_gateway_splits(raw_gateways, seed=seed, budget_pct=args.budget, device=device)
    input_dim = gateways[0]["train"].size(1)
    latent_dim = math.ceil(1 + math.sqrt(input_dim))  # 12 for N-BaIoT (d=115)

    global_model = PGSAE(
        input_dim=input_dim,
        hidden_dim=args.hidden_dim,
        latent_dim=latent_dim,
        s_min=args.s_min,
        s_max=args.s_max,
    ).to(device)

    best_state = copy.deepcopy(global_model.state_dict())
    best_val = float("inf")
    best_round = 0
    stale_rounds = 0
    rounds_done = 0

    n_gw = len(gateways)
    n_selected = max(1, int(round(n_gw * args.ratio)))
    sel_rng = np.random.default_rng(seed + 7)
    train_gen = torch.Generator(device=device).manual_seed(seed + 13)

    for rd in range(1, args.global_rounds + 1):
        rounds_done = rd
        if n_selected >= n_gw:
            selected_ids = list(range(n_gw))
        else:
            selected_ids = sel_rng.choice(n_gw, size=n_selected, replace=False).tolist()

        local_states, s_profiles = [], []
        for idx in selected_ids:
            st_k, sp_k = train_local_gateway(
                global_model=global_model,
                gateway=gateways[idx],
                local_epochs=args.local_epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                shrink_lambda=args.shrink_lambda,
                gamma=args.gamma,
                local_patience=args.local_patience,
                rng_gen=train_gen,
            )
            local_states.append(st_k)
            s_profiles.append(sp_k)

        new_state = aggregate_prec_avg(
            global_state=global_model.state_dict(),
            local_states=local_states,
            s_profiles=s_profiles,
            tau_prec=args.tau_prec,
        )
        global_model.load_state_dict(new_state)

        g_val = client_local_median_val_loss(
            global_model, gateways, shrink_lambda=args.shrink_lambda, gamma=args.gamma
        )
        if g_val < best_val - 1e-6:
            best_val = g_val
            best_round = rd
            best_state = copy.deepcopy(new_state)
            stale_rounds = 0
        else:
            stale_rounds += 1
            if stale_rounds >= args.global_patience:
                break

    global_model.load_state_dict(best_state)
    metrics = evaluate_edge_conformal(global_model, gateways, alpha=args.alpha)
    metrics["seed"] = seed
    metrics["best_round"] = best_round
    metrics["rounds_done"] = rounds_done
    metrics["elapsed_sec"] = round(time.time() - t0, 1)
    return metrics, global_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce FedPG-Zero on 10-gateway N-BaIoT splits."
    )
    parser.add_argument("--scenario", choices=["low_non_iid", "high_non_iid"], default="high_non_iid")
    parser.add_argument("--budget", type=int, choices=[40, 80], default=80,
                        help="Local benign training budget (80 = reclaimed zero-data setting, 40 = matched).")
    parser.add_argument("--ratio", type=float, default=0.5,
                        help="Fraction of gateways sampled per communication round (e.g. 0.5..1.0).")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 142, 242])
    parser.add_argument("--data-dir", type=str, default="./fedmse",
                        help="Path to cloned dino-chiio/fedmse repo or direct scenario folder.")
    parser.add_argument("--out-dir", type=str, default="./results_fedpg_zero")
    parser.add_argument("--num-gateways", type=int, default=10)

    # Core FedPG-Zero hyperparameters (paper defaults)
    parser.add_argument("--global-rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--hidden-dim", type=int, default=50)
    parser.add_argument("--shrink-lambda", type=float, default=10.0)
    parser.add_argument("--gamma", type=float, default=0.15)
    parser.add_argument("--s-min", type=float, default=-2.5)
    parser.add_argument("--s-max", type=float, default=2.5)
    parser.add_argument("--tau-prec", type=float, default=2.0)
    parser.add_argument("--alpha", type=float, default=0.05,
                        help="Split Conformal nominal FPR target.")
    parser.add_argument("--local-patience", type=int, default=10)
    parser.add_argument("--global-patience", type=int, default=5)
    parser.add_argument("--save-model", action="store_true",
                        help="Save pruned edge encoder weights (.pt) for each seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Locate or fetch the benchmark dataset
    if os.path.isdir(os.path.join(args.data_dir, "Client-1", "normal")):
        scenario_dir = args.data_dir
    else:
        extract_dir = prepare_fedmse_repo(args.data_dir)
        scenario_dir = find_scenario_dir(extract_dir, args.scenario, args.num_gateways)

    raw_gateways = load_raw_gateways(scenario_dir, args.num_gateways)
    print(
        f"FedPG-Zero | scenario={args.scenario} | budget={args.budget}% | "
        f"ratio={int(round(args.ratio * 100))}% | seeds={args.seeds} | device={device}"
    )

    all_runs = []
    for seed in args.seeds:
        res, model = run_fedpg_zero(raw_gateways, seed, args, device)
        all_runs.append(res)
        print(
            f"  seed={seed:<3d} | AUC={res['mean_auc']:.2f}% | Worst-GW={res['worst_gw_auc']:.2f}% | "
            f"PR-AUC={res['mean_pr_auc']:.2f}% | F1={res['mean_f1']:.2f}% | "
            f"FPR={res['mean_fpr']:.2f}% | best_rd={res['best_round']}/{res['rounds_done']} "
            f"({res['elapsed_sec']}s)"
        )
        if args.save_model:
            ckpt = out_dir / f"fedpg_zero_{args.scenario}_b{args.budget}_r{int(round(args.ratio*100))}_s{seed}_encoder.pt"
            torch.save(model.export_pruned_encoder_state(), ckpt)

    def mean_sd(vals):
        arr = np.asarray(vals, dtype=float)
        sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        return float(arr.mean()), sd

    m_auc, sd_auc = mean_sd([r["mean_auc"] for r in all_runs])
    m_wst, sd_wst = mean_sd([r["worst_gw_auc"] for r in all_runs])
    m_pr, _ = mean_sd([r["mean_pr_auc"] for r in all_runs])
    m_f1, _ = mean_sd([r["mean_f1"] for r in all_runs])
    m_fpr, _ = mean_sd([r["mean_fpr"] for r in all_runs])

    print("-" * 78)
    print(
        f"Summary ({len(all_runs)} seeds) | Mean AUC: {m_auc:.2f} +/- {sd_auc:.2f}% | "
        f"Worst-GW: {m_wst:.2f} +/- {sd_wst:.2f}% | PR-AUC: {m_pr:.2f}% | "
        f"Conf. F1: {m_f1:.2f}% | Emp. FPR: {m_fpr:.2f}%"
    )

    tag = f"{args.scenario}_b{args.budget}_r{int(round(args.ratio * 100))}"
    json_path = out_dir / f"fedpg_zero_{tag}.json"
    with open(json_path, "w") as f:
        json.dump(
            {
                "config": vars(args),
                "summary": {
                    "mean_auc": round(m_auc, 4),
                    "std_auc": round(sd_auc, 4),
                    "worst_gw_mean": round(m_wst, 4),
                    "worst_gw_std": round(sd_wst, 4),
                    "mean_pr_auc": round(m_pr, 4),
                    "mean_f1": round(m_f1, 4),
                    "mean_fpr": round(m_fpr, 4),
                },
                "runs": all_runs,
            },
            f,
            indent=2,
        )

    gw_rows = []
    for r in all_runs:
        for g in r["per_gateway"]:
            gw_rows.append({"seed": r["seed"], **g})
    pd.DataFrame(gw_rows).to_csv(out_dir / f"fedpg_zero_{tag}_gateways.csv", index=False)
    print(f"Saved results to {json_path}")


if __name__ == "__main__":
    main()
