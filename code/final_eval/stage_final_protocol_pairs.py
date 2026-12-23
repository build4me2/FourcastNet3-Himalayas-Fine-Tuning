#!/usr/bin/env python3
"""Stage FINAL-protocol global ICs → FCN3 Nepal crops → CDS ERA5 targets.

EVAL ONLY. No train. No .pt writes.
Uses Leonard FINAL_EVAL_PROTOCOL.md IC lists (hash-verified).

Steps:
  1. Load protocol IC JSON; fail hard on sha256 mismatch
  2. Stage global ERA5 ICs via ARCO (val+test by default) → data/final_eval_ics/
  3. GPU FCN3 crop rollout at report leads → runs/phase0/final_eval/pairs/forecast/
  4. CDS-primary Nepal targets from data/era5/raw/era5_single_YYYY-MM.nc
     (ARCO crop fallback only if CDS month missing)

Usage:
  cd ~/work/fcn3-himalayas/workspace
  ~/work/fcn3-himalayas/venv/bin/python code/final_eval/stage_final_protocol_pairs.py --help
  ~/work/fcn3-himalayas/venv/bin/python code/final_eval/stage_final_protocol_pairs.py --dry-run
  ~/work/fcn3-himalayas/venv/bin/python code/final_eval/stage_final_protocol_pairs.py --stage-ics --splits val,test
  ~/work/fcn3-himalayas/venv/bin/python code/final_eval/stage_final_protocol_pairs.py --crop --allow-gpu --splits val,test
  ~/work/fcn3-himalayas/venv/bin/python code/final_eval/stage_final_protocol_pairs.py --targets --splits val,test
  # Smoke:
  ~/work/fcn3-himalayas/venv/bin/python code/final_eval/stage_final_protocol_pairs.py --stage-ics --crop --targets \\
      --allow-gpu --ids ic_20200106_00,ic_20220110_00
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:
    yaml = None

PHASE0 = Path(__file__).resolve().parents[1] / "phase0"
if str(PHASE0) not in sys.path:
    sys.path.insert(0, str(PHASE0))

CDS_NAME = {"t2m": "t2m", "u10m": "u10", "v10m": "v10", "tcwv": "tcwv"}


def expand(p: str | Path) -> Path:
    return Path(str(p)).expanduser().resolve()


def load_cfg(path: Path) -> dict:
    if yaml is None:
        raise SystemExit("PyYAML required")
    return yaml.safe_load(path.read_text())


def sha256_ids(ids: list[str]) -> str:
    return hashlib.sha256(("\n".join(ids) + "\n").encode("utf-8")).hexdigest()


def parse_final_ic_id(ic_id: str) -> datetime:
    """ic_YYYYMMDD_HH → datetime UTC."""
    # ic_20200106_00
    parts = ic_id.split("_")
    if len(parts) != 3 or parts[0] != "ic":
        raise ValueError(f"bad FINAL IC id: {ic_id}")
    ymd, hh = parts[1], parts[2]
    return datetime(
        int(ymd[0:4]), int(ymd[4:6]), int(ymd[6:8]), int(hh), 0, 0, tzinfo=timezone.utc
    )


def season_of(dt: datetime) -> str:
    m = dt.month
    if m in (12, 1, 2):
        return "DJF"
    if m in (3, 4, 5):
        return "MAM"
    if m in (6, 7, 8):
        return "JJA"
    return "SON"


def load_protocol_ics(cfg: dict) -> dict:
    """Load + hash-verify protocol IC JSON. Fail hard on mismatch."""
    ics_cfg = cfg.get("ics") or {}
    path = expand(
        ics_cfg.get("protocol_json")
        or (cfg.get("paths") or {}).get(
            "protocol_ics", "~/work/fcn3-himalayas/workspace/docs/research/final_eval_protocol_ics.json"
        )
    )
    if not path.is_file():
        raise SystemExit(f"ERROR: missing protocol IC JSON: {path}")
    doc = json.loads(path.read_text())
    expected = (
        ics_cfg.get("expected_hashes_sha256")
        or doc.get("hashes_sha256_of_sorted_ic_ids_joined_by_newline")
        or {}
    )
    out = {"path": str(path), "doc": doc, "ids": {}, "hashes": {}}
    for split in ("train", "val", "test"):
        ids = list(doc.get(f"{split}_ids") or [])
        # Protocol lists are already sorted; still sort for hash stability
        ids_sorted = sorted(ids)
        if ids_sorted != ids:
            # keep protocol order for staging but hash must use sorted join
            pass
        h = sha256_ids(ids_sorted if ids == ids_sorted else sorted(ids))
        # Protocol says: sha256 of sorted IC ID strings joined by newline
        h = sha256_ids(sorted(ids))
        want = expected.get(split) or (
            doc.get("hashes_sha256_of_sorted_ic_ids_joined_by_newline") or {}
        ).get(split)
        if want and h != want:
            raise SystemExit(
                f"ERROR: IC hash mismatch on {split}: got {h} want {want} "
                f"(n={len(ids)}). Refusing to stage/score."
            )
        if not want:
            raise SystemExit(f"ERROR: no expected hash for split={split}")
        out["ids"][split] = list(ids)  # preserve protocol order
        out["hashes"][split] = h
    # floors
    floors = ics_cfg.get("floors") or {}
    if len(out["ids"]["val"]) < int(floors.get("val_min", 64)):
        raise SystemExit("ERROR: val IC count below floor")
    if len(out["ids"]["test"]) < int(floors.get("test_min", 64)):
        raise SystemExit("ERROR: test IC count below floor")
    print(
        f"protocol ICs OK hashes train={out['hashes']['train'][:12]}… "
        f"val={out['hashes']['val'][:12]}… test={out['hashes']['test'][:12]}… "
        f"n={ {s: len(out['ids'][s]) for s in out['ids']} }",
        flush=True,
    )
    return out


def manifest_path(cfg: dict) -> Path:
    return expand(
        (cfg.get("paths") or {}).get(
            "ic_manifest", "~/work/fcn3-himalayas/workspace/data/final_eval_ics/final_eval_ic_manifest.json"
        )
    )


def load_or_init_manifest(cfg: dict, proto: dict) -> dict:
    mp = manifest_path(cfg)
    if mp.is_file():
        man = json.loads(mp.read_text())
    else:
        man = {
            "schema": "final_eval_ic_manifest/v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "protocol": "FINAL_EVAL_PROTOCOL.md",
            "protocol_ics": proto["path"],
            "hashes_sha256": proto["hashes"],
            "claim_level": "pending_final_bars",
            "g1_claimable": False,
            "ics": [],
        }
    return man


def save_manifest(cfg: dict, man: dict) -> Path:
    mp = manifest_path(cfg)
    mp.parent.mkdir(parents=True, exist_ok=True)
    man["updated_utc"] = datetime.now(timezone.utc).isoformat()
    man["n_staged"] = sum(1 for ic in man.get("ics", []) if ic.get("status") == "staged")
    mp.write_text(json.dumps(man, indent=2) + "\n")
    return mp


def upsert_ic(man: dict, entry: dict) -> None:
    ics = man.setdefault("ics", [])
    for i, e in enumerate(ics):
        if e.get("id") == entry.get("id"):
            ics[i] = entry
            return
    ics.append(entry)


def stage_ics(
    cfg: dict,
    proto: dict,
    splits: list[str],
    ids_filter: set[str] | None,
    force: bool,
    dry_run: bool,
) -> int:
    from stage_g0_ics import fetch_arco, fcn3_channels, sha256_file, validate_array

    out_dir = expand(
        (cfg.get("paths") or {}).get("ic_dir", "~/work/fcn3-himalayas/workspace/data/final_eval_ics")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    channels = fcn3_channels()
    man = load_or_init_manifest(cfg, proto)
    man["hashes_sha256"] = proto["hashes"]
    man["protocol_ics"] = proto["path"]

    want: list[tuple[str, str]] = []
    for split in splits:
        for ic_id in proto["ids"].get(split, []):
            if ids_filter and ic_id not in ids_filter:
                continue
            want.append((split, ic_id))

    print(f"stage-ics: {len(want)} ICs → {out_dir}", flush=True)
    if dry_run:
        for split, ic_id in want[:5]:
            dt = parse_final_ic_id(ic_id)
            print(f"  dry {split} {ic_id} → {dt.isoformat()}", flush=True)
        print(f"  … ({len(want)} total)", flush=True)
        return 0

    import numpy as np

    ok_n = 0
    for i, (split, ic_id) in enumerate(want):
        dt = parse_final_ic_id(ic_id)
        # store naive ISO like prior manifests
        time_str = dt.replace(tzinfo=None).isoformat()
        tag = dt.strftime("%Y%m%dT%H%M")
        out_name = f"ic_{tag}_global.npy"
        out_path = out_dir / out_name
        t0 = time.time()
        # Hardlink from prior g0/tier0 staging if same time tag exists
        reuse_src = None
        for cand_dir in (
            expand("~/work/fcn3-himalayas/workspace/data/final_eval_ics"),
            expand("~/work/fcn3-himalayas/workspace/data/tier0_ics"),
            expand("~/work/fcn3-himalayas/workspace/data/g0_ics"),
        ):
            cand = cand_dir / out_name
            if cand.is_file() and cand.resolve() != out_path.resolve():
                reuse_src = cand
                break
            if cand.is_file() and cand_dir == out_dir:
                reuse_src = cand  # already in place
                break

        if out_path.is_file() and not force:
            arr = np.load(out_path, mmap_mode="r")
            info = validate_array(np.asarray(arr), channels)
            entry = {
                "id": ic_id,
                "time": time_str,
                "split": split,
                "season": season_of(dt),
                "path": str(out_path),
                "relative_path": out_name,
                "status": "staged",
                "bytes": out_path.stat().st_size,
                "sha256": sha256_file(out_path),
                "shape": list(arr.shape),
                "source": "arco",
                "note": "existing file validated",
                "is_nepal_crop": False,
                "is_random": False,
                "is_global": True,
            }
            upsert_ic(man, entry)
            ok_n += 1
            print(
                json.dumps({"reuse": ic_id, "split": split, "path": str(out_path)}),
                flush=True,
            )
        elif reuse_src is not None and reuse_src.resolve() != out_path.resolve() and not force:
            import os
            out_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(reuse_src, out_path)
                link_mode = "hardlink"
            except OSError:
                import shutil
                shutil.copy2(reuse_src, out_path)
                link_mode = "copy"
            arr = np.load(out_path, mmap_mode="r")
            info = validate_array(np.asarray(arr), channels)
            entry = {
                "id": ic_id,
                "time": time_str,
                "split": split,
                "season": season_of(dt),
                "path": str(out_path),
                "relative_path": out_name,
                "status": "staged",
                "bytes": out_path.stat().st_size,
                "sha256": sha256_file(out_path),
                "shape": list(arr.shape),
                "source": "hardlink_prior_stage",
                "reuse_from": str(reuse_src),
                "link_mode": link_mode,
                "is_nepal_crop": False,
                "is_random": False,
                "is_global": True,
            }
            upsert_ic(man, entry)
            ok_n += 1
            print(
                json.dumps({"hardlink": ic_id, "from": str(reuse_src), "mode": link_mode}),
                flush=True,
            )
        else:
            print(
                json.dumps({"fetch": ic_id, "split": split, "i": i + 1, "n": len(want)}),
                flush=True,
            )
            # fetch_arco expects naive or aware? stage_g0 uses parse_time → naive local-looking
            arr, meta = fetch_arco(dt.replace(tzinfo=None), channels, verbose=True)
            info = validate_array(arr, channels)
            np.save(out_path, arr.astype(np.float32, copy=False))
            entry = {
                "id": ic_id,
                "time": time_str,
                "split": split,
                "season": season_of(dt),
                "path": str(out_path),
                "relative_path": out_name,
                "status": "staged",
                "bytes": out_path.stat().st_size,
                "sha256": sha256_file(out_path),
                "shape": list(arr.shape),
                "source": "arco",
                "fetch_s": round(time.time() - t0, 2),
                "fetch_meta": {k: meta.get(k) for k in ("source_url", "fetch_s") if k in meta}
                if isinstance(meta, dict)
                else {},
                "validate": info,
                "is_nepal_crop": False,
                "is_random": False,
                "is_global": True,
            }
            upsert_ic(man, entry)
            ok_n += 1
            print(
                json.dumps(
                    {
                        "staged": ic_id,
                        "split": split,
                        "fetch_s": entry["fetch_s"],
                        "bytes": entry["bytes"],
                    }
                ),
                flush=True,
            )
        if (i + 1) % 5 == 0:
            save_manifest(cfg, man)
    mp = save_manifest(cfg, man)
    print(json.dumps({"ok": True, "staged": ok_n, "manifest": str(mp)}), flush=True)
    return 0


def run_crop(
    cfg: dict,
    splits: list[str],
    ids_filter: set[str] | None,
    allow_gpu: bool,
    dry_run: bool,
    members: int | None,
) -> int:
    # Serialize crop invocations (overlap pre-crop watcher vs final driver).
    import fcntl
    lock_path = expand("~/work/fcn3-himalayas/workspace/runs/phase0/final_eval/.crop.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    _crop_lock = open(lock_path, "w")
    print(f"waiting crop lock {lock_path}", flush=True)
    fcntl.flock(_crop_lock.fileno(), fcntl.LOCK_EX)
    print("acquired crop lock", flush=True)

    from tier0_crop_rollout import run_crop_rollout
    from g0_base import load_config, staged_ics, utc_now, wall_time_estimate

    man = json.loads(manifest_path(cfg).read_text())
    ics = staged_ics(man)
    if splits:
        want_splits = set(splits)
        ics = [ic for ic in ics if ic.get("split") in want_splits]
    if ids_filter:
        ics = [ic for ic in ics if ic.get("id") in ids_filter]
    if not ics:
        raise SystemExit("ERROR: no staged ICs for crop — run --stage-ics first")

    paths = cfg.get("paths") or {}
    gcfg = load_config(expand(paths.get("g0_config", "~/work/fcn3-himalayas/workspace/configs/g0_base.yaml")))
    box = {
        "lat_south": float((cfg.get("region") or {}).get("lat_south", 26.0)),
        "lat_north": float((cfg.get("region") or {}).get("lat_north", 31.0)),
        "lon_west": float((cfg.get("region") or {}).get("lon_west", 80.0)),
        "lon_east": float((cfg.get("region") or {}).get("lon_east", 89.0)),
    }
    # crop_nepal expects lat_lon_box keys
    box_roll = {
        "lat_south": box["lat_south"],
        "lat_north": box["lat_north"],
        "lon_west": box["lon_west"],
        "lon_east": box["lon_east"],
    }
    roll = cfg.get("rollout") or {}
    leads = list(roll.get("leads_h") or (cfg.get("leads") or {}).get("report_h") or [24, 48, 72, 96, 120])
    variables = list(roll.get("variables") or ["t2m", "u10m", "v10m", "tcwv"])
    n_members = int(members if members is not None else roll.get("ensemble_members", 1))
    seed0 = int(roll.get("seed0", 333))
    n_steps = max(leads) // 6
    out_dir = expand(paths.get("pairs_dir", "~/work/fcn3-himalayas/workspace/runs/phase0/final_eval/pairs"))

    report: dict[str, Any] = {
        "schema": "final_eval_crop_rollout/v1",
        "created_utc": utc_now(),
        "script": "code/final_eval/stage_final_protocol_pairs.py",
        "protocol": "FINAL_EVAL_PROTOCOL.md",
        "claim_level": "pending_final_bars",
        "g1_claimable": False,
        "box": box_roll,
        "leads_h": leads,
        "variables": variables,
        "n_ics": len(ics),
        "ensemble_members": n_members,
        "steps": n_steps,
        "seed0": seed0,
        "train": False,
        "frozen_fcn3": True,
        "ok": False,
        "wall_estimate": wall_time_estimate(
            n_ics=len(ics),
            n_members=n_members,
            n_steps=n_steps,
            s_per_step=5.0,
            load_s=30.0,
        ),
    }
    print(json.dumps({k: report[k] for k in ("n_ics", "leads_h", "ensemble_members", "wall_estimate")}, indent=2), flush=True)

    if dry_run:
        report["ok"] = True
        report["status"] = "dry_run"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "forecast_dry_run.json").write_text(json.dumps(report, indent=2))
        print("crop dry-run OK", flush=True)
        return 0

    if not allow_gpu:
        raise SystemExit("ERROR: crop needs --allow-gpu (Manisha greenlit FINAL eval)")

    # Skip ICs that already have forecast NPZ with matching lead set
    import numpy as np
    fc_dir = out_dir / "forecast"
    remaining = []
    skipped = []
    want_leads = [int(x) for x in leads]
    for ic in ics:
        ic_id = ic.get("id")
        matches = list(fc_dir.glob(f"{ic_id}_*_crop.npz")) if fc_dir.is_dir() else []
        keep = True
        if matches:
            try:
                z = np.load(matches[0], allow_pickle=True)
                have = [int(x) for x in z["leads_h"]]
                if have == want_leads:
                    keep = False
                    skipped.append(ic_id)
            except Exception:
                keep = True
        if keep:
            remaining.append(ic)
    print(json.dumps({"crop_skip_existing": len(skipped), "crop_remaining": len(remaining)}), flush=True)
    if not remaining:
        report["ok"] = True
        report["status"] = "crop_all_cached"
        report["skipped_ics"] = skipped
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "forecast_manifest.json").write_text(json.dumps(report, indent=2, default=str))
        print("all crops cached — nothing to roll", flush=True)
        return 0
    ics = remaining

    run_crop_rollout(
        gcfg,
        ics,
        n_members,
        n_steps,
        seed0,
        leads,
        variables,
        box_roll,
        out_dir,
        report,
    )
    report["created_utc_end"] = utc_now()
    out_dir.mkdir(parents=True, exist_ok=True)
    man_path = out_dir / "forecast_manifest.json"
    man_path.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({"ok": report.get("ok"), "manifest": str(man_path), "status": report.get("status")}, indent=2), flush=True)
    return 0 if report.get("ok") else 1


def cds_crop_at(
    raw_dir: Path,
    dt: datetime,
    channels: list[str],
) -> dict | None:
    """Extract Nepal crop frame from local audited CDS monthly NC."""
    import numpy as np
    import netCDF4 as nc

    # dt may be aware; file uses UTC seconds
    if dt.tzinfo is not None:
        dt_utc = dt.astimezone(timezone.utc).replace(tzinfo=None)
    else:
        dt_utc = dt
    fn = raw_dir / f"era5_single_{dt_utc.year:04d}-{dt_utc.month:02d}.nc"
    if not fn.is_file():
        return None
    ds = nc.Dataset(fn)
    try:
        if "valid_time" not in ds.variables:
            return None
        vt = np.asarray(ds.variables["valid_time"][:], dtype=np.int64)
        target = int(dt_utc.replace(tzinfo=timezone.utc).timestamp())
        hits = np.where(vt == target)[0]
        if hits.size == 0:
            return None
        ti = int(hits[0])
        lat = np.asarray(ds.variables["latitude"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["longitude"][:], dtype=np.float64)
        fields = []
        for ch in channels:
            cds = CDS_NAME.get(ch, ch)
            if cds not in ds.variables:
                return None
            fields.append(np.asarray(ds.variables[cds][ti], dtype=np.float32))
        return {
            "ok": True,
            "path": str(fn),
            "lat": lat,
            "lon": lon,
            "data": np.stack(fields, axis=0),  # (C,H,W)
            "source": "cds_era5_single_monthly",
        }
    finally:
        ds.close()


def build_targets(
    cfg: dict,
    splits: list[str],
    ids_filter: set[str] | None,
    dry_run: bool,
    allow_arco_fallback: bool,
) -> int:
    from arco_direct_fetch import fetch_crop_array

    paths = cfg.get("paths") or {}
    man = json.loads(manifest_path(cfg).read_text())
    ics = [ic for ic in man.get("ics", []) if ic.get("status") == "staged"]
    if splits:
        want_splits = set(splits)
        ics = [ic for ic in ics if ic.get("split") in want_splits]
    if ids_filter:
        ics = [ic for ic in ics if ic.get("id") in ids_filter]
    if not ics:
        raise SystemExit("ERROR: no staged ICs for targets")

    roll = cfg.get("rollout") or {}
    leads = list(roll.get("leads_h") or (cfg.get("leads") or {}).get("report_h") or [24, 48, 72, 96, 120])
    variables = list(roll.get("variables") or ["t2m", "u10m", "v10m", "tcwv"])
    # targets only need t2m/u10m/v10m for scoring; keep tcwv for format parity
    box = cfg.get("region") or {}
    raw_dir = expand(paths.get("era5_raw_dir", "~/work/fcn3-himalayas/workspace/data/era5/raw"))
    out_dir = expand(paths.get("pairs_dir", "~/work/fcn3-himalayas/workspace/runs/phase0/final_eval/pairs"))
    tgt_dir = out_dir / "targets"
    tgt_dir.mkdir(parents=True, exist_ok=True)

    print(f"targets: {len(ics)} ICs × leads {leads} CDS-primary under {raw_dir}", flush=True)
    if dry_run:
        for ic in ics[:3]:
            print(f"  dry {ic['id']} {ic['time']}", flush=True)
        return 0

    import numpy as np

    records = []
    t0 = time.time()
    n_cds = 0
    n_arco = 0
    for ic in ics:
        ic_id = ic["id"]
        ic_dt = datetime.fromisoformat(ic["time"].replace("Z", ""))
        frames = []
        sources = []
        lat = lon = None
        for lh in leads:
            vt = ic_dt + timedelta(hours=int(lh))
            local = cds_crop_at(raw_dir, vt, variables)
            if local and local.get("ok"):
                frames.append(local["data"])
                lat = local["lat"]
                lon = local["lon"]
                sources.append({"lead_h": lh, "source": "cds", "path": local["path"]})
                n_cds += 1
            elif allow_arco_fallback:
                print(
                    json.dumps({"arco_fallback": ic_id, "lead_h": lh, "valid": vt.isoformat()}),
                    flush=True,
                )
                arr, meta = fetch_crop_array(
                    variables,
                    vt,
                    lat_south=float(box.get("lat_south", 26.0)),
                    lat_north=float(box.get("lat_north", 31.0)),
                    lon_west=float(box.get("lon_west", 80.0)),
                    lon_east=float(box.get("lon_east", 89.0)),
                    verbose=False,
                )
                frames.append(arr.astype(np.float32))
                lat = np.asarray(meta["lat"], dtype=np.float64)
                lon = np.asarray(meta["lon"], dtype=np.float64)
                sources.append({"lead_h": lh, "source": "arco_fallback"})
                n_arco += 1
            else:
                raise SystemExit(
                    f"ERROR: CDS missing for {ic_id} lead={lh} valid={vt.isoformat()} "
                    f"(file era5_single_{vt.year:04d}-{vt.month:02d}.nc). "
                    f"Pass --allow-arco-fallback to use ARCO (protocol prefers CDS)."
                )
        stack = np.stack(frames, axis=0)  # (L,C,H,W)
        stem = f"{ic_id}_{ic_dt.strftime('%Y%m%dT%H%M')}_era5.npz"
        path = tgt_dir / stem
        np.savez_compressed(
            path,
            data=stack,
            variables=np.array(variables),
            leads_h=np.asarray(leads, dtype=np.int32),
            lat=lat,
            lon=lon,
            ic_id=np.array(ic_id),
            ic_time=np.array(ic["time"]),
            target=np.array("ERA5_CDS_audited"),
            source=np.array("cds_era5_single_monthly"),
        )
        rec = {
            "ic_id": ic_id,
            "ic_time": ic["time"],
            "path": str(path),
            "shape": list(stack.shape),
            "finite": bool(np.isfinite(stack).all()),
            "frame_sources": sources,
        }
        records.append(rec)
        print(json.dumps({"wrote_target": ic_id, "shape": rec["shape"]}), flush=True)

    man_out = {
        "schema": "final_eval_targets/v1",
        "protocol": "FINAL_EVAL_PROTOCOL.md",
        "target": "ERA5_CDS_audited",
        "preferred_source": "cds_era5_single_monthly",
        "arco_fallback_used": n_arco > 0,
        "n_frames_cds": n_cds,
        "n_frames_arco": n_arco,
        "leads_h": leads,
        "variables": variables,
        "n_ics": len(records),
        "ics": records,
        "wall_s": round(time.time() - t0, 2),
        "claim_level": "pending_final_bars",
        "g1_claimable": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    man_path = out_dir / "targets_manifest.json"
    man_path.write_text(json.dumps(man_out, indent=2, default=str))
    print(json.dumps({"ok": True, "manifest": str(man_path), "n_cds": n_cds, "n_arco": n_arco}), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--config",
        default="~/work/fcn3-himalayas/workspace/configs/final_eval_baselines.yaml",
    )
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stage-ics", action="store_true")
    ap.add_argument("--crop", action="store_true")
    ap.add_argument("--targets", action="store_true")
    ap.add_argument("--allow-gpu", action="store_true")
    ap.add_argument("--allow-arco-fallback", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--splits", default="val,test", help="Comma splits (default val,test)")
    ap.add_argument("--ids", default=None, help="Comma IC ids (smoke)")
    ap.add_argument("--members", type=int, default=None)
    ap.add_argument("--verify-hashes-only", action="store_true")
    args = ap.parse_args()

    cfg = load_cfg(expand(args.config))
    proto = load_protocol_ics(cfg)
    if args.verify_hashes_only:
        print("hashes OK", flush=True)
        return 0

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    ids_filter = None
    if args.ids:
        ids_filter = {x.strip() for x in args.ids.split(",") if x.strip()}

    if not (args.stage_ics or args.crop or args.targets or args.dry_run):
        ap.print_help()
        print("\nSpecify --stage-ics and/or --crop and/or --targets (or --dry-run).", file=sys.stderr)
        return 2

    if args.dry_run and not (args.stage_ics or args.crop or args.targets):
        # full dry overview
        print("=== FINAL protocol pairs dry-run ===", flush=True)
        for s in splits:
            print(f"  {s}: n={len(proto['ids'][s])} hash={proto['hashes'][s]}", flush=True)
        print(f"  pairs_dir={(cfg.get('paths') or {}).get('pairs_dir')}", flush=True)
        print(f"  ic_dir={(cfg.get('paths') or {}).get('ic_dir')}", flush=True)
        return 0

    rc = 0
    if args.stage_ics:
        rc = stage_ics(cfg, proto, splits, ids_filter, args.force, args.dry_run) or rc
    if args.crop:
        rc = run_crop(cfg, splits, ids_filter, args.allow_gpu, args.dry_run, args.members) or rc
    if args.targets:
        rc = build_targets(cfg, splits, ids_filter, args.dry_run, args.allow_arco_fallback) or rc
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
