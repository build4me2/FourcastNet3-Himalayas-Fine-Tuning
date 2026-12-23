#!/usr/bin/env python3
"""Parallel ARCO stage for FINAL protocol ICs (eval only).

Uses multiprocessing spawn + sync gcsfs to avoid ProcessPool/gcsfs asyncio
deadlocks that hang workers on futex_do_wait with idle GCS HTTPS.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

PHASE0 = Path(__file__).resolve().parents[1] / "phase0"
if str(PHASE0) not in sys.path:
    sys.path.insert(0, str(PHASE0))
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from stage_final_protocol_pairs import (  # noqa: E402
    expand,
    load_cfg,
    load_protocol_ics,
    load_or_init_manifest,
    save_manifest,
    upsert_ic,
    parse_final_ic_id,
    season_of,
)


def _worker_init() -> None:
    """Ensure workers never inherit a tainted asyncio/gcsfs loop."""
    os.environ.setdefault("GCSFS_DISABLE_ASYNC", "1")
    # Avoid BLAS oversubscription when many workers each spawn threads
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


def stage_one_ic(args: tuple) -> dict:
    """Worker: stage a single IC. Returns manifest entry."""
    ic_id, split, out_dir_s, force = args
    out_dir = Path(out_dir_s)
    sys.path.insert(0, str(PHASE0))
    from stage_g0_ics import fetch_arco, fcn3_channels, sha256_file, validate_array
    import numpy as np

    channels = fcn3_channels()
    dt = parse_final_ic_id(ic_id)
    time_str = dt.replace(tzinfo=None).isoformat()
    tag = dt.strftime("%Y%m%dT%H%M")
    out_name = f"ic_{tag}_global.npy"
    out_path = out_dir / out_name

    # hardlink reuse
    for cand_dir in (
        out_dir,
        Path.home() / "fourcastnet/data/tier0_ics",
        Path.home() / "fourcastnet/data/g0_ics",
    ):
        cand = cand_dir / out_name
        if cand.is_file():
            if cand.resolve() != out_path.resolve():
                out_path.parent.mkdir(parents=True, exist_ok=True)
                if out_path.exists() and force:
                    out_path.unlink()
                if not out_path.exists():
                    try:
                        os.link(cand, out_path)
                        mode = "hardlink"
                    except OSError:
                        import shutil

                        shutil.copy2(cand, out_path)
                        mode = "copy"
                else:
                    mode = "exists"
            else:
                mode = "exists"
            arr = np.load(out_path, mmap_mode="r")
            validate_array(np.asarray(arr), channels)
            return {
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
                "source": "hardlink_prior_stage" if mode != "exists" else "arco",
                "note": mode,
                "is_nepal_crop": False,
                "is_random": False,
                "is_global": True,
            }

    print(f"FETCH_START {ic_id} pid={os.getpid()}", flush=True)
    t0 = time.time()
    arr, meta = fetch_arco(dt.replace(tzinfo=None), channels, verbose=True)
    validate_array(arr, channels)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # atomic-ish write: save to temp then replace
    tmp = out_path.with_suffix(".partial.npy")
    np.save(tmp, arr.astype("float32", copy=False))
    tmp.replace(out_path)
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
        "is_nepal_crop": False,
        "is_random": False,
        "is_global": True,
    }
    print(f"FETCH_DONE {ic_id} fetch_s={entry['fetch_s']}", flush=True)
    return entry


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="~/work/fcn3-himalayas/workspace/configs/final_eval_baselines.yaml")
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="stage at most N missing ICs (0=all)")
    ap.add_argument(
        "--start-method",
        default="spawn",
        choices=("spawn", "forkserver", "fork"),
        help="multiprocessing start method (spawn avoids gcsfs fork deadlock)",
    )
    args = ap.parse_args()

    cfg = load_cfg(expand(args.config))
    proto = load_protocol_ics(cfg)
    out_dir = expand((cfg.get("paths") or {}).get("ic_dir", "~/work/fcn3-himalayas/workspace/data/final_eval_ics"))
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    work = []
    skipped = 0
    for split in splits:
        for ic_id in proto["ids"][split]:
            dt = parse_final_ic_id(ic_id)
            tag = dt.strftime("%Y%m%dT%H%M")
            out_name = f"ic_{tag}_global.npy"
            out_path = out_dir / out_name
            if out_path.is_file() and not args.force:
                skipped += 1
                continue
            work.append((ic_id, split, str(out_dir), args.force))
    if args.limit and args.limit > 0:
        work = work[: args.limit]

    man = load_or_init_manifest(cfg, proto)
    man["hashes_sha256"] = proto["hashes"]
    print(
        f"parallel stage {len(work)} ICs workers={args.workers} "
        f"start={args.start_method} skipped_existing={skipped}",
        flush=True,
    )
    if not work:
        print(json.dumps({"ok": True, "staged": 0, "skipped": skipped}), flush=True)
        return 0

    ctx = mp.get_context(args.start_method)
    done = 0
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=ctx,
        initializer=_worker_init,
    ) as ex:
        futs = {ex.submit(stage_one_ic, w): w[0] for w in work}
        for fut in as_completed(futs):
            ic_id = futs[fut]
            try:
                entry = fut.result()
            except Exception as e:
                print(json.dumps({"error": ic_id, "msg": str(e)}), flush=True)
                raise
            upsert_ic(man, entry)
            done += 1
            print(
                json.dumps(
                    {
                        "done": done,
                        "n": len(work),
                        "id": entry["id"],
                        "split": entry["split"],
                        "fetch_s": entry.get("fetch_s"),
                        "source": entry.get("source"),
                        "note": entry.get("note"),
                    }
                ),
                flush=True,
            )
            if done % 2 == 0 or done == len(work):
                save_manifest(cfg, man)

    mp_path = save_manifest(cfg, man)
    print(
        json.dumps(
            {"ok": True, "staged": done, "skipped": skipped, "manifest": str(mp_path)}
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
