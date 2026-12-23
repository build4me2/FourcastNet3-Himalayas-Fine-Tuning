#!/usr/bin/env python3
"""CPU scaffold: score three baselines on FINAL protocol → final_baselines.json.

Baselines (FINAL_EVAL_SUITE_RECIPE.md §8):
  1. raw FCN3 (no residual)
  2. Tier-0 adapter
  3. living runs/phase0/tier_a/v1_3_joint/ residual

Wind-vector LOCKED (same as score_living_wind_baseline.py):
  per-lead: sqrt( mean_over_valid_grid( (u_err^2 + v_err^2) / 2 ) )
  headline: lead-mean over gate leads {24,72,120}

Constraints:
  - No GPU train, no .pt writes, do not touch living weights
  - Do NOT invent floats — real scores only when PROTOCOL ICs exist
  - Missing ICs → exit cleanly explaining PROTOCOL required

Usage:
  cd ~/work/fcn3-himalayas/workspace
  python code/final_eval/score_final_baselines.py --help
  python code/final_eval/score_final_baselines.py --dry-run
  python code/final_eval/score_final_baselines.py --write-schema
  # Real scoring (blocked until FINAL_EVAL_PROTOCOL.md + filled IC lists):
  python code/final_eval/score_final_baselines.py --config configs/final_eval_baselines.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

try:
    import yaml
except ImportError:
    yaml = None

SCHEMA_VERSION = "final_baselines/v1"
BASELINES = ("raw_fcn3", "tier0", "living_v1_3_joint")
GATE_LEADS_DEFAULT = (24, 72, 120)
REPORT_LEADS_DEFAULT = (24, 48, 72, 96, 120)


def wind_vector_grid_pool(u_err, v_err, mask=None) -> float:
    """Locked per-lead wind-vector RMSE on a flat/2d error field.

    Definition (FINAL_EVAL_SUITE_RECIPE / living score_living_wind_baseline):
      sqrt( mean_over_valid_grid( (u_err^2 + v_err^2) / 2 ) )

    Pure numpy/list-friendly: no GPU, no CDS, no ICs. Used by unit tests and
    as the formula reference when real accumulate is wired.
    """
    try:
        import numpy as np
    except ImportError as e:  # pragma: no cover
        raise SystemExit("numpy required for wind_vector_grid_pool") from e

    u = np.asarray(u_err, dtype=np.float64).ravel()
    v = np.asarray(v_err, dtype=np.float64).ravel()
    if u.shape != v.shape:
        raise ValueError(f"u_err/v_err shape mismatch: {u.shape} vs {v.shape}")
    if mask is None:
        m = np.ones(u.shape, dtype=bool)
    else:
        m = np.asarray(mask, dtype=bool).ravel()
        if m.shape != u.shape:
            raise ValueError(f"mask shape mismatch: {m.shape} vs {u.shape}")
    if not np.any(m):
        raise ValueError("no valid grid points under mask")
    wvec = ((u[m] ** 2) + (v[m] ** 2)) / 2.0
    return float(np.sqrt(np.mean(wvec)))


def lead_mean(values_by_lead: dict, leads=None) -> float:
    """Mean of per-lead scalars over gate (default) or caller-supplied leads.

    Missing leads are skipped; requires at least one present value.
    """
    want = list(leads) if leads is not None else list(GATE_LEADS_DEFAULT)
    vals = []
    for lh in want:
        if lh in values_by_lead:
            vals.append(float(values_by_lead[lh]))
        elif str(lh) in values_by_lead:
            vals.append(float(values_by_lead[str(lh)]))
    if not vals:
        raise ValueError(f"no per-lead values for leads={want}")
    return float(sum(vals) / len(vals))


def wind_vector_lead_mean_from_errors(
    errors_by_lead: dict,
    leads=None,
    mask=None,
) -> dict:
    """Grid-pool each lead then lead-mean over gate/report leads.

    errors_by_lead: {lead_h: (u_err, v_err[, mask])} with optional shared mask.
    Returns per_lead wind_vector_rmse + headline lead_mean.
    """
    want = list(leads) if leads is not None else list(GATE_LEADS_DEFAULT)
    per_lead = {}
    for lh in want:
        if lh not in errors_by_lead and str(lh) not in errors_by_lead:
            continue
        pair = errors_by_lead.get(lh, errors_by_lead.get(str(lh)))
        u_err, v_err = pair[0], pair[1]
        m = pair[2] if len(pair) > 2 else mask
        per_lead[int(lh)] = wind_vector_grid_pool(u_err, v_err, mask=m)
    return {
        "per_lead": {str(k): v for k, v in per_lead.items()},
        "lead_mean": lead_mean(per_lead, leads=want) if per_lead else None,
        "leads_h": [int(k) for k in per_lead.keys()],
        "definition": (
            "sqrt(mean((u_err^2+v_err^2)/2)) grid-pooled then lead-mean"
        ),
    }



def expand(p: str | Path) -> Path:
    return Path(str(p)).expanduser().resolve()


def load_cfg(path: Path) -> dict:
    if yaml is None:
        raise SystemExit("PyYAML required: pip install pyyaml")
    return yaml.safe_load(path.read_text())


def md5_file(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wind_vector_definition(cfg: dict) -> dict:
    wv = cfg.get("wind_vector") or {}
    leads = (cfg.get("leads") or {}).get("gate_h") or list(GATE_LEADS_DEFAULT)
    return {
        "formula": wv.get(
            "formula", "sqrt(mean((u_err^2 + v_err^2)/2))"
        ),
        "pool": wv.get("pool", "grid_then_lead_mean"),
        "channels": list(wv.get("channels") or ["u10m", "v10m"]),
        "valid_mask": wv.get("valid_mask", "elev_bin_id >= 0"),
        "gate_leads_h": list(leads),
        "headline": f"lead_mean over gate leads {list(leads)}",
        "locked_with": "code/tier_a/v1_3_joint/score_living_wind_baseline.py",
    }


def empty_metric_block(leads: list[int]) -> dict:
    """Placeholder metric slots — null floats until real score."""
    per_lead = {
        str(lh): {
            "n": None,
            "t2m_rmse": None,
            "u10m_rmse": None,
            "v10m_rmse": None,
            "wind_vector_rmse": None,
        }
        for lh in leads
    }
    return {
        "per_lead": per_lead,
        "grid_pooled_gate_leads": {
            "n": None,
            "t2m_rmse": None,
            "u10m_rmse": None,
            "v10m_rmse": None,
            "wind_vector_rmse": None,
        },
        "lead_mean": {
            "t2m_rmse": None,
            "u10m_rmse": None,
            "v10m_rmse": None,
            "wind_vector_rmse": None,
            "leads_h": list(leads),
            "definition": (
                "mean over leads of per-lead grid-pooled RMSE; "
                "wind_vector per-lead = sqrt(mean((u_err^2+v_err^2)/2))"
            ),
        },
        "t2m_val_plus_120h": None,
        "status": "PENDING_PROTOCOL_ICS",
    }


def build_schema_placeholder(cfg: dict) -> dict:
    """Write-only schema/placeholder JSON — no invented skill floats."""
    gate = list((cfg.get("leads") or {}).get("gate_h") or GATE_LEADS_DEFAULT)
    report = list((cfg.get("leads") or {}).get("report_h") or REPORT_LEADS_DEFAULT)
    ys = cfg.get("year_split") or {}
    ics = cfg.get("ics") or {}
    region = cfg.get("region") or {}
    baselines_cfg = cfg.get("baselines") or {}
    living = baselines_cfg.get("living_v1_3_joint") or {}
    living_ckpt = expand(living.get("ckpt") or "~/work/fcn3-himalayas/workspace/runs/phase0/tier_a/v1_3_joint/best_residual.pt")

    split_template = {
        b: empty_metric_block(gate) for b in BASELINES
    }
    # report leads sidecar (P1)
    report_template = {
        b: {
            "per_lead": {
                str(lh): {
                    "n": None,
                    "t2m_rmse": None,
                    "u10m_rmse": None,
                    "v10m_rmse": None,
                    "wind_vector_rmse": None,
                }
                for lh in report
            },
            "status": "PENDING_PROTOCOL_ICS",
        }
        for b in BASELINES
    }

    return {
        "schema": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "SCHEMA_PLACEHOLDER",
        "scored": False,
        "recipe": cfg.get("recipe", "docs/research/FINAL_EVAL_SUITE_RECIPE.md"),
        "call": cfg.get("call", "docs/research/FINAL_EVAL_SUITE_CALL.md"),
        "claim_level": cfg.get("claim_level", "pending_final_protocol"),
        "g1_claimable": False,
        "box": {
            "lat_south": region.get("lat_south", 26.0),
            "lat_north": region.get("lat_north", 31.0),
            "lon_west": region.get("lon_west", 80.0),
            "lon_east": region.get("lon_east", 89.0),
        },
        "wind_vector_definition": wind_vector_definition(cfg),
        "leads": {"gate_h": gate, "report_h": report},
        "variables_out": list(cfg.get("variables_out") or ["t2m", "u10m", "v10m"]),
        "year_split": {
            "status": ys.get("status", "TODO_PENDING_ARCHIVE_AUDIT"),
            "train": list(ys.get("train") or []),
            "val": list(ys.get("val") or []),
            "test": list(ys.get("test") or []),
            "interim_legacy_bridge": ys.get("interim_legacy_bridge"),
        },
        "ics": {
            "status": ics.get("status", "TODO_PENDING_FINAL_EVAL_PROTOCOL"),
            "n_train": len(ics.get("train_ids") or []),
            "n_val": len(ics.get("val_ids") or []),
            "n_test": len(ics.get("test_ids") or []),
            "train_ids_sha256": None,
            "val_ids_sha256": None,
            "test_ids_sha256": None,
            "floors": ics.get("floors"),
            "note": "IC lists empty until FINAL_EVAL_PROTOCOL.md; do not invent ICs.",
        },
        "baselines": {
            "raw_fcn3": {
                "role": "absolute_floor",
                "residual": False,
                "ckpt": None,
            },
            "tier0": {
                "role": "lightweight_adapter_reference",
                "adapter_maps": str(
                    (baselines_cfg.get("tier0") or {}).get(
                        "adapter_maps",
                        "~/work/fcn3-himalayas/workspace/runs/phase0/tier0/tier0_bias_maps.nc",
                    )
                ),
                "residual": False,
            },
            "living_v1_3_joint": {
                "role": "continuity_promote_bar",
                "residual": True,
                "ckpt": str(living_ckpt),
                "ckpt_md5": md5_file(living_ckpt),
                "ckpt_present": living_ckpt.is_file(),
                "note": "read-only; do not overwrite living weights",
            },
        },
        "splits": {
            "val": split_template,
            "test": {b: empty_metric_block(gate) for b in BASELINES},
        },
        "report_leads": {
            "val": report_template,
            "test": {
                b: {
                    "per_lead": {
                        str(lh): {
                            "n": None,
                            "t2m_rmse": None,
                            "u10m_rmse": None,
                            "v10m_rmse": None,
                            "wind_vector_rmse": None,
                        }
                        for lh in report
                    },
                    "status": "PENDING_PROTOCOL_ICS",
                }
                for b in BASELINES
            },
        },
        "legacy_bridge": {
            "enabled": bool((cfg.get("legacy_bridge") or {}).get("enabled", True)),
            "protocol": (cfg.get("legacy_bridge") or {}).get(
                "protocol", "thick2_12_16_16"
            ),
            "status": "STUB",
            "scorer": "code/final_eval/thick2_legacy_bridge.py",
            "note": (
                "Re-score FINAL ckpt on thick-2 12/16/16 interim protocol for "
                "continuity vs living 1.770/1.775/1.982 and WV 0.69560/0.73877. "
                "Report + honesty only — not a second promote path."
            ),
            "scores": None,
        },
        "pass_fail_schema": {
            "note": "Numeric bars TBD from this JSON after real score; Leonard FINAL_EVAL_BARS_CALL.md",
            "A_vs_raw": [
                "val t2m pooled strictly < measured raw val t2m",
                "test t2m pooled strictly < measured raw test t2m",
                "val +120h t2m <= measured raw val +120h",
                "val & test wind-vector strictly < measured raw WV",
                "n_eligible_saves >= 1; reload=composite_eligible",
            ],
            "B_vs_tier0": [
                "val t2m strictly < measured Tier-0 val t2m",
                "test t2m strictly < measured Tier-0 test t2m",
            ],
            "C_vs_living_on_FINAL": [
                "val t2m strictly < living re-score val t2m",
                "test t2m strictly < living re-score test t2m",
                "val & test wind-vector strictly < living re-score WV",
            ],
            "final_g1_candidate_pass": "A ∧ B ∧ C (floats not frozen yet)",
        },
        "honesty": list(
            cfg.get("honesty")
            or [
                "No FINAL train until archive audit + protocol + baselines + bars call + Manisha.",
                "Do not invent beat-this K bars.",
                "Living v1_3_joint remains interim_era5.",
            ]
        ),
        "non_claims": [
            "Not global WeatherBench 2 / FCN3 leaderboard SOTA",
            "Not operational NWP replacement over Nepal",
            "Not km-scale CorrDiff / RCM downscaling",
            "Not precip skill",
            "Not IMDAA / station-verified",
            "Not calibrated probabilistic ensembles",
            "Interim thick-2 / v1_3_joint remain interim_era5 — do not relabel as FINAL",
        ],
    }


def validate_schema(doc: dict) -> list[str]:
    """Return list of validation errors (empty = OK)."""
    errs: list[str] = []
    if doc.get("schema") != SCHEMA_VERSION:
        errs.append(f"schema must be {SCHEMA_VERSION}, got {doc.get('schema')}")
    if "splits" not in doc:
        errs.append("missing splits")
    else:
        for split in ("val", "test"):
            if split not in doc["splits"]:
                errs.append(f"missing splits.{split}")
                continue
            for b in BASELINES:
                if b not in doc["splits"][split]:
                    errs.append(f"missing splits.{split}.{b}")
    if doc.get("g1_claimable") is True and not doc.get("scored"):
        errs.append("g1_claimable cannot be true on unscored placeholder")
    wv = doc.get("wind_vector_definition") or {}
    if "sqrt" not in str(wv.get("formula", "")):
        errs.append("wind_vector_definition.formula must include locked sqrt form")
    box = doc.get("box") or {}
    if box.get("lat_south") != 26.0 or box.get("lat_north") != 31.0:
        errs.append("box lat must be 26–31N")
    if box.get("lon_west") != 80.0 or box.get("lon_east") != 89.0:
        errs.append("box lon must be 80–89E")
    return errs

def sha256_ids(ids: list[str]) -> str:
    return hashlib.sha256(("\n".join(ids) + "\n").encode("utf-8")).hexdigest()


def load_and_verify_protocol_ics(cfg: dict) -> dict:
    """Load FINAL IC JSON; fail hard on hash mismatch. Mutates cfg['ics'] ids."""
    ics_cfg = cfg.setdefault("ics", {})
    path = expand(
        ics_cfg.get("protocol_json")
        or (cfg.get("paths") or {}).get(
            "protocol_ics", "~/work/fcn3-himalayas/workspace/docs/research/final_eval_protocol_ics.json"
        )
    )
    if not path.is_file():
        raise FileNotFoundError(f"protocol IC JSON missing: {path}")
    doc = json.loads(path.read_text())
    expected = (
        ics_cfg.get("expected_hashes_sha256")
        or doc.get("hashes_sha256_of_sorted_ic_ids_joined_by_newline")
        or {}
    )
    hashes = {}
    for split in ("train", "val", "test"):
        ids = list(doc.get(f"{split}_ids") or [])
        h = sha256_ids(sorted(ids))
        want = expected.get(split)
        if not want:
            raise RuntimeError(f"no expected sha256 for {split}")
        if h != want:
            raise RuntimeError(
                f"IC hash mismatch {split}: got {h} want {want} (n={len(ids)})"
            )
        ics_cfg[f"{split}_ids"] = ids
        hashes[split] = h
    ics_cfg["status"] = "LOCKED_FINAL_EVAL_PROTOCOL"
    ics_cfg["protocol_json"] = str(path)
    ics_cfg["verified_hashes_sha256"] = hashes
    # years from protocol if yaml still TODO
    ys = cfg.setdefault("year_split", {})
    ydoc = doc.get("year_split") or {}
    if not ys.get("train") and ydoc.get("train_year_list"):
        ys["train"] = list(ydoc["train_year_list"])
        ys["val"] = list(ydoc["val_year_list"])
        ys["test"] = list(ydoc["test_year_list"])
        ys["status"] = "LOCKED_FINAL_EVAL_PROTOCOL"
    return {"path": str(path), "hashes": hashes, "doc": doc}


def protocol_ready(cfg: dict) -> tuple[bool, str]:
    """True iff years + protocol IC JSON hashes verify."""
    reasons = []
    protocol = expand(
        (cfg.get("paths") or {}).get(
            "protocol_doc", "~/work/fcn3-himalayas/workspace/docs/research/FINAL_EVAL_PROTOCOL.md"
        )
    )
    if not protocol.is_file():
        reasons.append(f"missing {protocol}")
    try:
        load_and_verify_protocol_ics(cfg)
    except Exception as e:
        reasons.append(str(e))
    ys = cfg.get("year_split") or {}
    if not (ys.get("train") and ys.get("val") and ys.get("test")):
        reasons.append("year_split train/val/test empty")
    ics = cfg.get("ics") or {}
    if not (ics.get("val_ids") and ics.get("test_ids")):
        reasons.append("ics val/test_ids empty after protocol load")
    if reasons:
        return False, "; ".join(reasons)
    return True, "protocol years + hashed ICs verified"


def load_tier0_bias_maps(path: Path, variables: list[str]) -> dict:
    """Load constant bias maps; prefer lead-specific when present."""
    import netCDF4 as nc
    import numpy as np

    ds = nc.Dataset(path)
    try:
        maps: dict[str, Any] = {"path": str(path)}
        for var in variables:
            general = f"{var}_bias_const"
            if general in ds.variables:
                maps[("general", var)] = np.asarray(ds.variables[general][:], dtype=np.float32)
            for lh in (24, 48, 72, 96, 120):
                name = f"{var}_l{int(lh):03d}_bias_const"
                if name in ds.variables:
                    maps[(int(lh), var)] = np.asarray(ds.variables[name][:], dtype=np.float32)
        return maps
    finally:
        ds.close()


def tier0_bias_for_lead(maps: dict, var: str, lead_h: int):
    import numpy as np

    if (int(lead_h), var) in maps:
        return maps[(int(lead_h), var)]
    # nearest gate lead among available lead-specific keys
    lead_keys = sorted({k[0] for k in maps if isinstance(k, tuple) and k[0] != "general" and k[1] == var})
    if lead_keys:
        nearest = min(lead_keys, key=lambda L: (abs(L - int(lead_h)), L))
        return maps[(nearest, var)]
    if ("general", var) in maps:
        return maps[("general", var)]
    return None


def accumulate_from_pairs(
    samples: list[dict],
    *,
    mode: str,
    model=None,
    device=None,
    bias_maps: dict | None = None,
    variables_out: list[str] | None = None,
) -> dict:
    """Accumulate RMSE stats over flat samples.

    mode: raw | tier0 | living
    sample keys: pred_out (C,H,W), truth, bin_id, lead_h, elev_norm, pred (in vars), lead_norm
    """
    import numpy as np
    import torch

    from collections import defaultdict

    vout = list(variables_out or ["t2m", "u10m", "v10m"])
    idx = {v: i for i, v in enumerate(vout)}
    leads = defaultdict(lambda: {
        "t2m_sq": 0.0, "u_sq": 0.0, "v_sq": 0.0, "wvec_sum": 0.0, "n": 0
    })
    if model is not None:
        model.eval()

    for s in samples:
        lh = int(s["lead_h"])
        bin_id = np.asarray(s["bin_id"])
        m = bin_id >= 0
        n = int(m.sum())
        if n == 0:
            continue
        pred = np.asarray(s["pred_out"], dtype=np.float32)  # (C,H,W)
        truth = np.asarray(s["truth"], dtype=np.float32)

        if mode == "raw":
            corr = pred
        elif mode == "tier0":
            corr = pred.copy()
            assert bias_maps is not None
            for v in vout:
                b = tier0_bias_for_lead(bias_maps, v, lh)
                if b is None:
                    raise RuntimeError(f"no Tier-0 bias map for {v} lead={lh}")
                corr[idx[v]] = corr[idx[v]] + b
        elif mode == "living":
            assert model is not None and device is not None
            # Build x like TierAResidualDataset
            elev_norm = np.asarray(s["elev_norm"], dtype=np.float32)
            lead_norm = np.float32(s["lead_norm"])
            lead_map = np.full_like(elev_norm, float(lead_norm), dtype=np.float32)
            xin = np.asarray(s["pred"], dtype=np.float32)  # variables_in
            x = np.concatenate([xin, elev_norm[None, ...], lead_map[None, ...]], axis=0)
            xt = torch.from_numpy(x[None, ...]).to(device)
            with torch.no_grad():
                residual = model(xt)[0].detach().cpu().numpy().astype(np.float32)
            corr = pred + residual
        else:
            raise ValueError(mode)

        t_e = (corr[idx["t2m"]] - truth[idx["t2m"]])[m]
        u_e = (corr[idx["u10m"]] - truth[idx["u10m"]])[m]
        v_e = (corr[idx["v10m"]] - truth[idx["v10m"]])[m]
        a = leads[lh]
        a["t2m_sq"] += float((t_e ** 2).sum())
        a["u_sq"] += float((u_e ** 2).sum())
        a["v_sq"] += float((v_e ** 2).sum())
        a["wvec_sum"] += float((((u_e ** 2) + (v_e ** 2)) / 2.0).sum())
        a["n"] += n
    return dict(leads)


def summarize_acc(leads_acc: dict, want_leads) -> dict:
    import numpy as np

    want = list(want_leads)
    per_lead = {}
    for lh in want:
        a = leads_acc.get(lh) or leads_acc.get(int(lh))
        if not a or a["n"] <= 0:
            continue
        n = a["n"]
        per_lead[str(lh)] = {
            "n": n,
            "t2m_rmse": float(np.sqrt(a["t2m_sq"] / n)),
            "u10m_rmse": float(np.sqrt(a["u_sq"] / n)),
            "v10m_rmse": float(np.sqrt(a["v_sq"] / n)),
            "wind_vector_rmse": float(np.sqrt(a["wvec_sum"] / n)),
        }
    tot = {"t2m_sq": 0.0, "u_sq": 0.0, "v_sq": 0.0, "wvec_sum": 0.0, "n": 0}
    for lh in want:
        a = leads_acc.get(lh) or leads_acc.get(int(lh))
        if not a:
            continue
        for k in tot:
            tot[k] += a[k]
    n = tot["n"]
    pooled = None
    if n > 0:
        pooled = {
            "n": n,
            "t2m_rmse": float(np.sqrt(tot["t2m_sq"] / n)),
            "u10m_rmse": float(np.sqrt(tot["u_sq"] / n)),
            "v10m_rmse": float(np.sqrt(tot["v_sq"] / n)),
            "wind_vector_rmse": float(np.sqrt(tot["wvec_sum"] / n)),
        }

    def lm(key):
        vals = [per_lead[str(lh)][key] for lh in want if str(lh) in per_lead]
        return float(sum(vals) / len(vals)) if vals else None

    return {
        "per_lead": per_lead,
        "grid_pooled_gate_leads": pooled,
        "lead_mean": {
            "t2m_rmse": lm("t2m_rmse"),
            "u10m_rmse": lm("u10m_rmse"),
            "v10m_rmse": lm("v10m_rmse"),
            "wind_vector_rmse": lm("wind_vector_rmse"),
            "leads_h": list(want),
            "definition": (
                "mean over leads of per-lead grid-pooled RMSE; "
                "wind_vector per-lead = sqrt(mean((u_err^2+v_err^2)/2))"
            ),
        },
        "t2m_val_plus_120h": (per_lead.get("120") or {}).get("t2m_rmse"),
        "status": "SCORED",
    }


def metric_block_from_summary(summary: dict, gate: list[int]) -> dict:
    """Map summarize_acc output into schema empty_metric_block shape."""
    block = empty_metric_block(gate)
    block["per_lead"] = {
        str(lh): summary["per_lead"].get(str(lh))
        or {"n": None, "t2m_rmse": None, "u10m_rmse": None, "v10m_rmse": None, "wind_vector_rmse": None}
        for lh in gate
    }
    # fill only present
    for lh in gate:
        if str(lh) in summary["per_lead"]:
            block["per_lead"][str(lh)] = summary["per_lead"][str(lh)]
    block["grid_pooled_gate_leads"] = summary.get("grid_pooled_gate_leads")
    block["lead_mean"] = summary.get("lead_mean")
    block["t2m_val_plus_120h"] = summary.get("t2m_val_plus_120h")
    block["status"] = summary.get("status", "SCORED")
    return block


def report_block_from_acc(leads_acc: dict, report_leads: list[int]) -> dict:
    summary = summarize_acc(leads_acc, report_leads)
    return {
        "per_lead": {
            str(lh): summary["per_lead"].get(str(lh))
            or {"n": None, "t2m_rmse": None, "u10m_rmse": None, "v10m_rmse": None, "wind_vector_rmse": None}
            for lh in report_leads
        },
        "status": "SCORED",
    }


def dry_run(cfg: dict, cfg_path: Path) -> int:
    ready, reason = protocol_ready(cfg)
    living = (cfg.get("baselines") or {}).get("living_v1_3_joint") or {}
    ckpt = expand(living.get("ckpt") or "~/work/fcn3-himalayas/workspace/runs/phase0/tier_a/v1_3_joint/best_residual.pt")
    out = expand(
        (cfg.get("paths") or {}).get(
            "out_json", "~/work/fcn3-himalayas/workspace/runs/phase0/final_eval/final_baselines.json"
        )
    )
    pairs = expand((cfg.get("paths") or {}).get("pairs_dir", "~/work/fcn3-himalayas/workspace/runs/phase0/final_eval/pairs"))
    print("=== score_final_baselines dry-run (eval only, no train) ===")
    print(f"config:     {cfg_path}")
    print(f"out:        {out}")
    print(f"pairs:      {pairs} forecast={(pairs/'forecast').is_dir()} targets={(pairs/'targets').is_dir()}")
    print(f"box:        26–31N / 80–89E")
    print(f"gate leads: {(cfg.get('leads') or {}).get('gate_h')}")
    print(f"report:     {(cfg.get('leads') or {}).get('report_h')}")
    print(f"living ckpt present: {ckpt.is_file()}  md5={md5_file(ckpt)}")
    print(f"protocol ready: {ready}")
    print(f"  reason: {reason}")
    if ready:
        ics = cfg.get("ics") or {}
        print(
            f"  n_train/val/test={len(ics.get('train_ids') or [])}/"
            f"{len(ics.get('val_ids') or [])}/{len(ics.get('test_ids') or [])}"
        )
        print(f"  hashes={ics.get('verified_hashes_sha256')}")
    doc = build_schema_placeholder(cfg)
    verrs = validate_schema(doc)
    print(f"schema validation: {'OK' if not verrs else verrs}")
    if not ready:
        print("\nPROTOCOL required before real scoring.")
        return 0
    print("Protocol verified — invoke without --dry-run once pairs staged.")
    return 0


def write_schema(cfg: dict, out_path: Path) -> int:
    try:
        load_and_verify_protocol_ics(cfg)
    except Exception:
        pass
    doc = build_schema_placeholder(cfg)
    # enrich ics hashes if verified
    ics = cfg.get("ics") or {}
    if ics.get("verified_hashes_sha256"):
        doc["ics"]["status"] = "LOCKED_FINAL_EVAL_PROTOCOL"
        doc["ics"]["n_train"] = len(ics.get("train_ids") or [])
        doc["ics"]["n_val"] = len(ics.get("val_ids") or [])
        doc["ics"]["n_test"] = len(ics.get("test_ids") or [])
        doc["ics"]["train_ids_sha256"] = ics["verified_hashes_sha256"].get("train")
        doc["ics"]["val_ids_sha256"] = ics["verified_hashes_sha256"].get("val")
        doc["ics"]["test_ids_sha256"] = ics["verified_hashes_sha256"].get("test")
        doc["ics"]["note"] = "Loaded from final_eval_protocol_ics.json; hashes verified."
    if (cfg.get("year_split") or {}).get("status") == "LOCKED_FINAL_EVAL_PROTOCOL":
        doc["year_split"]["status"] = "LOCKED_FINAL_EVAL_PROTOCOL"
        doc["year_split"]["train"] = list((cfg.get("year_split") or {}).get("train") or [])
        doc["year_split"]["val"] = list((cfg.get("year_split") or {}).get("val") or [])
        doc["year_split"]["test"] = list((cfg.get("year_split") or {}).get("test") or [])
    verrs = validate_schema(doc)
    if verrs:
        print("SCHEMA VALIDATION FAILED:", verrs, file=sys.stderr)
        return 2
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote schema placeholder {out_path} (scored=false; no invented floats)")
    return 0


def score_real(cfg: dict, out_path: Path, device_name: str = "cpu", max_ics: int | None = None) -> int:
    """Score raw / Tier-0 / living on FINAL pairs. Eval only — no .pt writes."""
    ready, reason = protocol_ready(cfg)
    if not ready:
        print(
            "ERROR: PROTOCOL required — cannot score final_baselines.json yet.\n"
            f"  {reason}\n"
            "  Use --write-schema for placeholder only; do not invent floats.",
            file=sys.stderr,
        )
        write_schema(cfg, out_path)
        return 1

    import numpy as np
    import torch

    # Reuse Tier-A dataset helpers
    joint_dir = expand("~/work/fcn3-himalayas/workspace/code/tier_a/v1_3_joint")
    if str(joint_dir) not in sys.path:
        sys.path.insert(0, str(joint_dir))
    from dataset import load_elevation, load_pair_samples  # noqa: E402
    from model import build_model  # noqa: E402

    paths = cfg.get("paths") or {}
    pairs_dir = expand(paths.get("pairs_dir", "~/work/fcn3-himalayas/workspace/runs/phase0/final_eval/pairs"))
    elev_path = expand(paths.get("elevation_mask", "~/work/fcn3-himalayas/workspace/data/masks/w_R_elevation.nc"))
    if not (pairs_dir / "forecast").is_dir() or not (pairs_dir / "targets").is_dir():
        print(
            f"ERROR: pairs not staged under {pairs_dir} "
            "(need forecast/ + targets/). Run stage_final_protocol_pairs.py first.",
            file=sys.stderr,
        )
        return 1

    gate = list((cfg.get("leads") or {}).get("gate_h") or GATE_LEADS_DEFAULT)
    report_leads = list((cfg.get("leads") or {}).get("report_h") or REPORT_LEADS_DEFAULT)
    # load samples for all report leads so report sidecar is filled
    leads_load = sorted(set(gate) | set(report_leads))
    vin = list(cfg.get("variables_in") or ["t2m", "u10m", "v10m"])
    vout = list(cfg.get("variables_out") or ["t2m", "u10m", "v10m"])
    elev = load_elevation(elev_path)

    ics = cfg["ics"]
    score_splits = list((ics.get("score_splits") or ["val", "test"]))
    living_cfg = (cfg.get("baselines") or {}).get("living_v1_3_joint") or {}
    ckpt_path = expand(living_cfg.get("ckpt") or "~/work/fcn3-himalayas/workspace/runs/phase0/tier_a/v1_3_joint/best_residual.pt")
    md5_before = md5_file(ckpt_path)
    if not ckpt_path.is_file():
        print(f"ERROR: living ckpt missing: {ckpt_path}", file=sys.stderr)
        return 1

    tier0_cfg = (cfg.get("baselines") or {}).get("tier0") or {}
    bias_path = expand(
        tier0_cfg.get("adapter_maps") or "~/work/fcn3-himalayas/workspace/runs/phase0/tier0/tier0_bias_maps.nc"
    )
    if not bias_path.is_file():
        print(f"ERROR: Tier-0 bias maps missing: {bias_path}", file=sys.stderr)
        return 1
    bias_maps = load_tier0_bias_maps(bias_path, vout)

    device = torch.device(
        device_name if (device_name != "cuda" or torch.cuda.is_available()) else "cpu"
    )
    # Build residual model from joint yaml
    joint_yaml = expand(paths.get("joint_config", "~/work/fcn3-himalayas/workspace/configs/tier_a_v1_3_joint.yaml"))
    joint_cfg = load_cfg(joint_yaml)
    model = build_model(joint_cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt
    model.load_state_dict(state)
    model.eval()

    doc = build_schema_placeholder(cfg)
    doc["status"] = "SCORED"
    doc["scored"] = True
    doc["created_utc"] = datetime.now(timezone.utc).isoformat()
    doc["claim_level"] = cfg.get("claim_level", "pending_final_bars")
    doc["g1_claimable"] = False
    doc["ics"]["status"] = "LOCKED_FINAL_EVAL_PROTOCOL"
    doc["ics"]["n_train"] = len(ics.get("train_ids") or [])
    doc["ics"]["n_val"] = len(ics.get("val_ids") or [])
    doc["ics"]["n_test"] = len(ics.get("test_ids") or [])
    doc["ics"]["train_ids_sha256"] = ics["verified_hashes_sha256"]["train"]
    doc["ics"]["val_ids_sha256"] = ics["verified_hashes_sha256"]["val"]
    doc["ics"]["test_ids_sha256"] = ics["verified_hashes_sha256"]["test"]
    doc["ics"]["note"] = "Hashes verified against final_eval_protocol_ics.json on load."
    doc["year_split"]["status"] = "LOCKED_FINAL_EVAL_PROTOCOL"
    doc["year_split"]["train"] = list((cfg.get("year_split") or {}).get("train") or [])
    doc["year_split"]["val"] = list((cfg.get("year_split") or {}).get("val") or [])
    doc["year_split"]["test"] = list((cfg.get("year_split") or {}).get("test") or [])
    doc["baselines"]["living_v1_3_joint"]["ckpt_md5"] = md5_before
    doc["baselines"]["living_v1_3_joint"]["ckpt_present"] = True
    doc["baselines"]["tier0"]["adapter_maps"] = str(bias_path)
    doc["pairs_dir"] = str(pairs_dir)
    doc["device"] = str(device)
    doc["score_splits"] = score_splits

    for split in score_splits:
        want_ids = list(ics.get(f"{split}_ids") or [])
        if max_ics:
            want_ids = want_ids[: int(max_ics)]
        print(f"loading {split} n_ics={len(want_ids)} leads={leads_load}", flush=True)
        # Fail hard if any requested IC lacks forecast+target (no silent shrink)
        fc_dir = pairs_dir / "forecast"
        tg_dir = pairs_dir / "targets"
        missing = []
        for ic_id in want_ids:
            if not list(fc_dir.glob(f"{ic_id}_*_crop.npz")):
                missing.append(f"forecast:{ic_id}")
            if not list(tg_dir.glob(f"{ic_id}_*_era5.npz")):
                missing.append(f"target:{ic_id}")
        if missing:
            print(
                f"ERROR: {split} missing {len(missing)} pair files (showing ≤10): {missing[:10]}",
                file=sys.stderr,
            )
            return 1
        samples = load_pair_samples(
            pairs_dir, want_ids, vin, vout, leads_load, elev, use_members=False
        )
        print(f"  samples={len(samples)}", flush=True)

        raw_acc = accumulate_from_pairs(samples, mode="raw", variables_out=vout)
        t0_acc = accumulate_from_pairs(
            samples, mode="tier0", bias_maps=bias_maps, variables_out=vout
        )
        liv_acc = accumulate_from_pairs(
            samples,
            mode="living",
            model=model,
            device=device,
            variables_out=vout,
        )

        raw_sum = summarize_acc(raw_acc, gate)
        t0_sum = summarize_acc(t0_acc, gate)
        liv_sum = summarize_acc(liv_acc, gate)

        doc["splits"][split] = {
            "raw_fcn3": metric_block_from_summary(raw_sum, gate),
            "tier0": metric_block_from_summary(t0_sum, gate),
            "living_v1_3_joint": metric_block_from_summary(liv_sum, gate),
        }
        doc["report_leads"][split] = {
            "raw_fcn3": report_block_from_acc(raw_acc, report_leads),
            "tier0": report_block_from_acc(t0_acc, report_leads),
            "living_v1_3_joint": report_block_from_acc(liv_acc, report_leads),
        }
        print(
            f"{split} t2m pooled raw={raw_sum['grid_pooled_gate_leads']['t2m_rmse']:.6f} "
            f"tier0={t0_sum['grid_pooled_gate_leads']['t2m_rmse']:.6f} "
            f"living={liv_sum['grid_pooled_gate_leads']['t2m_rmse']:.6f}",
            flush=True,
        )
        print(
            f"{split} WV lead_mean raw={raw_sum['lead_mean']['wind_vector_rmse']:.6f} "
            f"tier0={t0_sum['lead_mean']['wind_vector_rmse']:.6f} "
            f"living={liv_sum['lead_mean']['wind_vector_rmse']:.6f}",
            flush=True,
        )
        print(
            f"{split} +120h t2m raw={raw_sum['t2m_val_plus_120h']:.6f} "
            f"living={liv_sum['t2m_val_plus_120h']:.6f}",
            flush=True,
        )

    # Headline convenience table
    def _pull(split, base, key_path):
        cur = doc["splits"][split][base]
        for k in key_path:
            cur = cur[k]
        return cur

    doc["headline_table"] = {
        split: {
            base: {
                "t2m_pooled_gate": _pull(split, base, ["grid_pooled_gate_leads", "t2m_rmse"]),
                "t2m_plus_120h": _pull(split, base, ["t2m_val_plus_120h"]),
                "wind_vector_lead_mean": _pull(split, base, ["lead_mean", "wind_vector_rmse"]),
            }
            for base in BASELINES
        }
        for split in score_splits
    }

    md5_after = md5_file(ckpt_path)
    if md5_before != md5_after:
        print("ERROR: living ckpt MD5 changed during score — abort write", file=sys.stderr)
        return 2
    doc["living_ckpt_md5_unchanged"] = True

    verrs = validate_schema(doc)
    if verrs:
        print("SCHEMA VALIDATION FAILED:", verrs, file=sys.stderr)
        return 2

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote SCORED {out_path} (g1_claimable=false; living md5={md5_before})", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Score FINAL baselines (raw FCN3 / Tier-0 / living v1_3_joint). "
            "Eval only. No train. No invented floats. Hash-verify protocol ICs."
        )
    )
    ap.add_argument(
        "--config",
        default="~/work/fcn3-himalayas/workspace/configs/final_eval_baselines.yaml",
    )
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--write-schema", action="store_true")
    ap.add_argument("--validate-only", action="store_true")
    ap.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device for living residual forward (no train)",
    )
    ap.add_argument(
        "--max-ics",
        type=int,
        default=None,
        help="Smoke: cap ICs per split",
    )
    args = ap.parse_args()

    cfg_path = expand(args.config)
    if not cfg_path.is_file():
        print(f"ERROR: config not found: {cfg_path}", file=sys.stderr)
        return 2
    cfg = load_cfg(cfg_path)
    out_path = expand(
        args.out
        or (cfg.get("paths") or {}).get(
            "out_json", "~/work/fcn3-himalayas/workspace/runs/phase0/final_eval/final_baselines.json"
        )
    )

    if args.validate_only:
        if not out_path.is_file():
            print(f"ERROR: missing {out_path}", file=sys.stderr)
            return 2
        doc = json.loads(out_path.read_text())
        verrs = validate_schema(doc)
        if verrs:
            print("FAIL:", verrs)
            return 2
        print(f"OK schema {doc.get('schema')} scored={doc.get('scored')} @ {out_path}")
        return 0

    if args.dry_run:
        return dry_run(cfg, cfg_path)

    if args.write_schema:
        return write_schema(cfg, out_path)

    return score_real(cfg, out_path, device_name=args.device, max_ics=args.max_ics)


if __name__ == "__main__":
    raise SystemExit(main())
