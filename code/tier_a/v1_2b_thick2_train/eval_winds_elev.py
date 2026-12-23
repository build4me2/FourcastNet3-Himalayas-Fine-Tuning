#!/usr/bin/env python3
"""Read-only winds+t2m elev/lead eval for living residual.

Loads frozen best_residual.pt; does NOT write weights or overwrite
tier_a_v1_2b_thick2_train_results.json. Writes CSV under tables/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

# local imports
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import build_loaders, expand  # noqa: E402
from model import build_model  # noqa: E402

ELEV_LABELS = {
    0: "[0,1500)m",
    1: "[1500,3000)m",
    2: "[3000,4500)m",
    3: "[4500,9000]m",
}


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cfg(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def year_splits(cfg: dict) -> dict[str, list[str]]:
    ys = cfg["year_split"]
    return {
        "train": list(ys["train_ids"]),
        "val": list(ys["val_ids"]),
        "test": list(ys["test_ids"]),
    }


@torch.no_grad()
def score_split(model, loader, device, variables_out: list[str]) -> list[dict]:
    """Accumulate SSE for raw FCN3 and residual-corrected, per var/lead/elev."""
    # key: (var, lead|None, elev|None) -> sq_raw, sq_corr, n
    acc: dict[tuple, dict] = defaultdict(lambda: {"sq_raw": 0.0, "sq_corr": 0.0, "n": 0})

    def add(var, lead, elev, sq_r, sq_c, n):
        k = (var, lead, elev)
        acc[k]["sq_raw"] += sq_r
        acc[k]["sq_corr"] += sq_c
        acc[k]["n"] += n

    model.eval()
    for batch in loader:
        x = batch["x"].to(device)
        pred_out = batch["pred_out"].to(device)
        truth = batch["truth"].to(device)
        bin_id = batch["bin_id"].to(device)
        leads = batch["lead_h"]
        res = model(x)
        corr = pred_out + res
        B = x.shape[0]
        for b in range(B):
            lh = int(leads[b].item() if hasattr(leads[b], "item") else leads[b])
            m = bin_id[b] >= 0
            n_m = int(m.sum().item())
            if n_m == 0:
                continue
            for ci, var in enumerate(variables_out):
                raw_e = (pred_out[b, ci] - truth[b, ci]).float()
                cor_e = (corr[b, ci] - truth[b, ci]).float()
                sq_r = float((raw_e[m] ** 2).sum().item())
                sq_c = float((cor_e[m] ** 2).sum().item())
                add(var, None, None, sq_r, sq_c, n_m)  # pooled
                add(var, lh, None, sq_r, sq_c, n_m)  # by lead
                for bb in range(4):
                    mb = bin_id[b] == bb
                    nn = int(mb.sum().item())
                    if nn == 0:
                        continue
                    sq_rb = float((raw_e[mb] ** 2).sum().item())
                    sq_cb = float((cor_e[mb] ** 2).sum().item())
                    add(var, None, bb, sq_rb, sq_cb, nn)  # by elev
                    add(var, lh, bb, sq_rb, sq_cb, nn)  # lead x elev

    rows = []
    for (var, lead, elev), v in sorted(
        acc.items(), key=lambda t: (t[0][0], t[0][1] is not None, t[0][1] or 0, t[0][2] is not None, t[0][2] or 0)
    ):
        n = v["n"]
        if n <= 0:
            continue
        if lead is None and elev is None:
            scope = "pooled"
        elif lead is not None and elev is None:
            scope = f"lead_{lead}h"
        elif lead is None and elev is not None:
            scope = f"elev_bin_{elev}"
        else:
            scope = f"lead_{lead}h_elev_bin_{elev}"
        rows.append(
            {
                "variable": var,
                "scope": scope,
                "lead_h": "" if lead is None else lead,
                "elev_bin": "" if elev is None else elev,
                "elev_label": "" if elev is None else ELEV_LABELS.get(elev, str(elev)),
                "rmse_raw": float(np.sqrt(v["sq_raw"] / n)),
                "rmse_tier_a": float(np.sqrt(v["sq_corr"] / n)),
                "n": n,
            }
        )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        default="~/work/fcn3-himalayas/workspace/configs/tier_a_v1_2b_thick2_train.yaml",
    )
    ap.add_argument(
        "--ckpt",
        default="~/work/fcn3-himalayas/workspace/runs/phase0/tier_a/v1_2b_thick2_train/best_residual.pt",
    )
    ap.add_argument(
        "--out-csv",
        default="~/work/fcn3-himalayas/workspace/runs/phase0/tier_a/v1_2b_thick2_train/tables/living_residual_winds_elev_lead.csv",
    )
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()

    cfg_path = expand(args.config)
    ckpt_path = expand(args.ckpt)
    out_csv = expand(args.out_csv)
    md5_before = md5(ckpt_path)

    cfg = load_cfg(cfg_path)
    splits = year_splits(cfg)
    device = torch.device(
        args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    )

    loaders = build_loaders(cfg, splits, use_members_train=False)
    model = build_model(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt
    model.load_state_dict(state)
    model.eval()

    vout = list(cfg["variables_out"])
    all_rows = []
    for split in ("train_self", "val", "test"):
        loader_key = "train" if split == "train_self" else split
        rows = score_split(model, loaders[loader_key], device, vout)
        for r in rows:
            r["split"] = split
            all_rows.append(r)
        # quick headline
        for var in vout:
            pooled = next(r for r in rows if r["variable"] == var and r["scope"] == "pooled")
            print(
                f"{split} {var} pooled raw={pooled['rmse_raw']:.6f} "
                f"tier_a={pooled['rmse_tier_a']:.6f} n={pooled['n']}",
                flush=True,
            )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "split",
        "variable",
        "scope",
        "lead_h",
        "elev_bin",
        "elev_label",
        "rmse_raw",
        "rmse_tier_a",
        "n",
    ]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r[k] for k in fields})

    md5_after = md5(ckpt_path)
    if md5_before != md5_after:
        print("ERROR: ckpt MD5 changed — abort", file=sys.stderr)
        return 2
    meta = {
        "ckpt": str(ckpt_path),
        "ckpt_md5": md5_before,
        "config": str(cfg_path),
        "out_csv": str(out_csv),
        "device": str(device),
        "variables_out": vout,
        "n_rows": len(all_rows),
        "note": "eval_only; did not overwrite best_residual.pt or living results JSON",
    }
    meta_path = out_csv.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {out_csv} ({len(all_rows)} rows); ckpt md5 unchanged {md5_before}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
