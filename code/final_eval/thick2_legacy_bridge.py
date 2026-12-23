#!/usr/bin/env python3
"""Thick-2 legacy bridge: re-score living ckpt on interim 12/16/16.

FINAL_EVAL_SUITE_RECIPE.md §1 — report + honesty only, not a promote path.
Reuses score_living_wind_baseline accumulate/summarize on thick-2 pairs.
Does NOT write .pt files. Does NOT overwrite living weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None

LIVING_CONTINUITY = {
    "source": "docs/research/TIER_A_V1_3_JOINT_CALL.md + claim_16ic",
    "val_t2m_pooled": 1.770077,
    "test_t2m_pooled_16ic": 1.774864,
    "val_t2m_plus_120h": 1.982401,
    "val_wind_vector_lead_mean": 0.69560168,
    "test_wind_vector_lead_mean": 0.73876564,
    "protocol": "thick2_12_16_16",
    "holdout_expand": "v2",
    "bars_set": "thick2",
}


def expand(p: str | Path) -> Path:
    return Path(str(p)).expanduser().resolve()


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def score_bridge(cfg_path: Path, ckpt_path: Path, out: Path, device_name: str) -> int:
    import torch

    joint_dir = expand("~/work/fcn3-himalayas/workspace/code/tier_a/v1_3_joint")
    if str(joint_dir) not in sys.path:
        sys.path.insert(0, str(joint_dir))
    from dataset import build_loaders, expand as dexpand  # noqa: E402
    from model import build_model  # noqa: E402
    from score_living_wind_baseline import accumulate, summarize  # noqa: E402

    if yaml is None:
        raise SystemExit("PyYAML required")
    cfg = yaml.safe_load(cfg_path.read_text())
    ys = cfg["year_split"]
    splits = {
        "train": list(ys["train_ids"]),
        "val": list(ys["val_ids"]),
        "test": list(ys["test_ids"]),
    }
    md5_before = md5(ckpt_path)
    device = torch.device(
        device_name if (device_name != "cuda" or torch.cuda.is_available()) else "cpu"
    )
    loaders = build_loaders(cfg, splits, use_members_train=False)
    vout = list(cfg["variables_out"])
    model = build_model(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt
    model.load_state_dict(state)

    scores = {}
    for split in ("val", "test"):
        liv_acc = accumulate(model, loaders[split], device, vout, apply_residual=True)
        raw_acc = accumulate(None, loaders[split], device, vout, apply_residual=False)
        liv = summarize(liv_acc)
        raw = summarize(raw_acc)
        scores[split] = {
            "living_residual": {
                "t2m_pooled": liv["grid_pooled_all_leads"]["t2m_rmse"],
                "t2m_plus_120h": (liv["per_lead"].get("120") or {}).get("t2m_rmse"),
                "wind_vector_lead_mean": liv["lead_mean"]["wind_vector_rmse"],
                "per_lead": liv["per_lead"],
                "lead_mean": liv["lead_mean"],
            },
            "raw_fcn3": {
                "t2m_pooled": raw["grid_pooled_all_leads"]["t2m_rmse"],
                "t2m_plus_120h": (raw["per_lead"].get("120") or {}).get("t2m_rmse"),
                "wind_vector_lead_mean": raw["lead_mean"]["wind_vector_rmse"],
            },
        }
        print(
            f"thick2 bridge {split}: living t2m={scores[split]['living_residual']['t2m_pooled']:.6f} "
            f"WV={scores[split]['living_residual']['wind_vector_lead_mean']:.6f}",
            flush=True,
        )

    md5_after = md5(ckpt_path)
    if md5_before != md5_after:
        print("ERROR: living ckpt MD5 changed", file=sys.stderr)
        return 2

    doc = {
        "schema": "thick2_legacy_bridge/v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "SCORED",
        "scored": True,
        "protocol": "thick2_12_16_16",
        "role": "continuity_table_only",
        "not_promote_path": True,
        "ckpt": str(ckpt_path),
        "ckpt_md5": md5_before,
        "ckpt_present": True,
        "config": str(cfg_path),
        "device": str(device),
        "living_continuity_reference": LIVING_CONTINUITY,
        "scores": {
            "val": {
                "t2m_pooled": scores["val"]["living_residual"]["t2m_pooled"],
                "t2m_plus_120h": scores["val"]["living_residual"]["t2m_plus_120h"],
                "wind_vector_lead_mean": scores["val"]["living_residual"]["wind_vector_lead_mean"],
            },
            "test": {
                "t2m_pooled": scores["test"]["living_residual"]["t2m_pooled"],
                "t2m_plus_120h": scores["test"]["living_residual"]["t2m_plus_120h"],
                "wind_vector_lead_mean": scores["test"]["living_residual"]["wind_vector_lead_mean"],
            },
        },
        "scores_detail": scores,
        "vs_continuity_reference": {
            "val_t2m_delta": scores["val"]["living_residual"]["t2m_pooled"]
            - LIVING_CONTINUITY["val_t2m_pooled"],
            "test_t2m_delta": scores["test"]["living_residual"]["t2m_pooled"]
            - LIVING_CONTINUITY["test_t2m_pooled_16ic"],
            "val_wv_delta": scores["val"]["living_residual"]["wind_vector_lead_mean"]
            - LIVING_CONTINUITY["val_wind_vector_lead_mean"],
            "test_wv_delta": scores["test"]["living_residual"]["wind_vector_lead_mean"]
            - LIVING_CONTINUITY["test_wind_vector_lead_mean"],
        },
        "note": (
            "Re-scored living v1_3_joint on thick-2 interim ICs for continuity table. "
            "Report + honesty only — not a G1/FINAL promote path."
        ),
        "wind_vector_definition": (
            "sqrt(mean((u_err^2+v_err^2)/2)) grid-pooled then lead-mean "
            "over {24,72,120}"
        ),
        "g1_claimable": False,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote SCORED bridge {out}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Thick-2 legacy bridge: continuity re-score on interim 12/16/16. "
            "Report-only. No train."
        )
    )
    ap.add_argument(
        "--config",
        default="~/work/fcn3-himalayas/workspace/configs/tier_a_v1_3_joint.yaml",
    )
    ap.add_argument("--ckpt", default=None)
    ap.add_argument(
        "--out",
        default="~/work/fcn3-himalayas/workspace/runs/phase0/final_eval/thick2_legacy_bridge.json",
    )
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--write-stub", action="store_true")
    ap.add_argument("--score", action="store_true", help="Run real thick-2 re-score")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = ap.parse_args()

    cfg_path = expand(args.config)
    ckpt = expand(
        args.ckpt
        or "~/work/fcn3-himalayas/workspace/runs/phase0/tier_a/v1_3_joint/best_residual.pt"
    )
    out = expand(args.out)

    print("=== thick2_legacy_bridge ===")
    print(f"config: {cfg_path} present={cfg_path.is_file()}")
    print(f"ckpt:   {ckpt} present={ckpt.is_file()}")
    print(f"out:    {out}")
    print("continuity reference (living interim; do not invent new bars):")
    for k, v in LIVING_CONTINUITY.items():
        print(f"  {k}: {v}")

    if args.dry_run:
        print("dry-run OK — real bridge: pass --score")
        print("NOTE: bridge is report+honesty only; not a G1/FINAL promote path")
        return 0

    if args.score:
        return score_bridge(cfg_path, ckpt, out, args.device)

    # Default / --write-stub: stub JSON
    doc = {
        "schema": "thick2_legacy_bridge/v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "STUB",
        "scored": False,
        "protocol": "thick2_12_16_16",
        "role": "continuity_table_only",
        "not_promote_path": True,
        "ckpt": str(ckpt),
        "ckpt_present": ckpt.is_file(),
        "config": str(cfg_path),
        "living_continuity_reference": LIVING_CONTINUITY,
        "scores": {
            "val": {"t2m_pooled": None, "t2m_plus_120h": None, "wind_vector_lead_mean": None},
            "test": {"t2m_pooled": None, "wind_vector_lead_mean": None},
        },
        "note": (
            "Stub only. Pass --score to re-score living ckpt on thick-2 interim ICs."
        ),
        "wind_vector_definition": (
            "sqrt(mean((u_err^2+v_err^2)/2)) grid-pooled then lead-mean "
            "over {24,72,120}"
        ),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote stub {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
