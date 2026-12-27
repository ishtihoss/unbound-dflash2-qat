#!/usr/bin/env python3
"""Head-to-head live generation benchmark on the 20 strictly held-out validation prompts
comparing Stock Meta NVFP4 DFlash-2 vs Stage-2 Unbound-QAT NVFP4 DFlash-2 on NVIDIA GB10.
"""
from __future__ import annotations

import os

import json
import pathlib
import subprocess
import sys
import time
from typing import Any, Dict, List

ABLATE_BIN = os.environ.get("ABLATE_BIN", "./mengine/build-spark/apps/mengine-ablate")
TARGET_DIR = os.environ.get("TARGET_DIR", "./models/Muse-Glimmer-1.5-30B-Unbound-FP8")
STOCK_DFLASH = os.environ.get("TEMPLATE_NVFP4_DIR", "./models/Muse-Glimmer-1.5-30B-NVFP4-assistant")
STAGE2_DFLASH = os.environ.get("OUT_NVFP4_DIR", "./models/Muse-Glimmer-1.5-30B-Unbound-NVFP4-assistant")
VAL_INDEX = pathlib.Path(os.environ.get("VAL_INDEX", "./data/stage1_dataset/val_index.jsonl"))
OUT_REPORT = pathlib.Path(os.environ.get("OUT_REPORT", "./ab_val20_report.json"))


class AblateWorker:
    def __init__(self, dflash_dir: str) -> None:
        cmd = [
            ABLATE_BIN,
            "--model-dir",
            TARGET_DIR,
            "--dflash-dir",
            dflash_dir,
            "--ctx",
            "32768",
            "--no-vision",
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )
        resp = self.call({"cmd": "ping"})
        if not resp.get("ok"):
            raise RuntimeError(f"ping failed: {resp}")

    def call(self, req: Dict[str, Any]) -> Dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("ablate worker EOF")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"ablate cmd error: {resp}")
        return resp

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()


def eval_drafter(label: str, dflash_dir: str, records: List[Dict[str, Any]]) -> Dict[str, Any]:
    print(f"\n=== Evaluating {label} ({dflash_dir}) ===", flush=True)
    w = AblateWorker(dflash_dir)
    try:
        # Warmup both greedy and sampled tree CUDA graphs before timing!
        warm_ids = records[0]["ids"][: records[0]["prompt_len"]]
        w.call({
            "cmd": "generate",
            "seqs": [warm_ids],
            "max_new": 64,
            "temperature": 0.0,
            "use_dflash": True,
            "use_tree": True,
            "draft_k": 15,
        })
        w.call({
            "cmd": "generate",
            "seqs": [warm_ids],
            "max_new": 64,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "seed": 777,
            "use_dflash": True,
            "use_tree": True,
            "draft_k": 15,
        })

        sampled_rows = []
        by_cat: Dict[str, Dict[str, float]] = {}
        tot_toks = 0
        tot_secs = 0.0

        for idx, rec in enumerate(records):
            cat = rec.get("category") or rec.get("domain") or "general"
            p_ids = rec["ids"][: rec["prompt_len"]]
            r = w.call({
                "cmd": "generate",
                "seqs": [p_ids],
                "max_new": 256,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 64,
                "seed": 1000 + idx,
                "use_dflash": True,
                "use_tree": True,
                "draft_k": 15,
            })
            ntok = int(r["total_tokens"])
            secs = float(r["seconds"])
            tps = float(r["tokens_per_sec"])
            tot_toks += ntok
            tot_secs += secs
            c = by_cat.setdefault(cat, {"tokens": 0.0, "seconds": 0.0, "count": 0.0})
            c["tokens"] += ntok
            c["seconds"] += secs
            c["count"] += 1
            sampled_rows.append({
                "idx": idx,
                "category": cat,
                "prompt_len": len(p_ids),
                "tokens": ntok,
                "seconds": secs,
                "tok_s": tps,
            })
            print(f"  [{label} sampled {idx+1:02d}/{len(records)} | {cat:12s}] {ntok:3d} tok in {secs:5.2f}s = {tps:5.2f} tok/s", flush=True)

        # Greedy subset (1 per category, up to 4 records) for lossless identity & greedy speed
        seen_cats: Dict[str, int] = {}
        greedy_indices: List[int] = []
        for idx, rec in enumerate(records):
            cat = rec.get("category") or rec.get("domain") or "general"
            if seen_cats.get(cat, 0) < 1 and len(greedy_indices) < 4:
                seen_cats[cat] = seen_cats.get(cat, 0) + 1
                greedy_indices.append(idx)

        greedy_rows = []
        g_toks = 0
        g_secs = 0.0
        for idx in greedy_indices:
            rec = records[idx]
            cat = rec.get("category") or rec.get("domain") or "general"
            p_ids = rec["ids"][: rec["prompt_len"]]
            r = w.call({
                "cmd": "generate",
                "seqs": [p_ids],
                "max_new": 256,
                "temperature": 0.0,
                "use_dflash": True,
                "use_tree": True,
                "draft_k": 15,
            })
            ntok = int(r["total_tokens"])
            secs = float(r["seconds"])
            tps = float(r["tokens_per_sec"])
            g_toks += ntok
            g_secs += secs
            greedy_rows.append({
                "idx": idx,
                "category": cat,
                "tokens": ntok,
                "seconds": secs,
                "tok_s": tps,
                "gen_ids": r["gen_ids"][0],
            })
            print(f"  [{label} greedy  idx={idx:02d} | {cat:12s}] {ntok:3d} tok in {secs:5.2f}s = {tps:5.2f} tok/s", flush=True)

        cat_summary = {
            k: {
                "count": int(v["count"]),
                "tokens": int(v["tokens"]),
                "seconds": v["seconds"],
                "tok_s": v["tokens"] / max(1e-9, v["seconds"]),
            }
            for k, v in by_cat.items()
        }
        return {
            "label": label,
            "dflash_dir": dflash_dir,
            "sampled_overall_tok_s": tot_toks / max(1e-9, tot_secs),
            "sampled_total_tokens": tot_toks,
            "sampled_total_seconds": tot_secs,
            "sampled_by_category": cat_summary,
            "sampled_rows": sampled_rows,
            "greedy_overall_tok_s": g_toks / max(1e-9, g_secs),
            "greedy_total_tokens": g_toks,
            "greedy_total_seconds": g_secs,
            "greedy_rows": greedy_rows,
        }
    finally:
        w.close()


def main() -> None:
    records = [json.loads(ln) for ln in VAL_INDEX.read_text().splitlines() if ln.strip()]
    print(f"Loaded {len(records)} strictly held-out validation traces from {VAL_INDEX}", flush=True)

    stock = eval_drafter("stock_nvfp4", STOCK_DFLASH, records)
    stage2 = eval_drafter("unbound_qat_stage2_nvfp4", STAGE2_DFLASH, records)

    # Compare greedy token-for-token exact match prefix lengths
    exact_matches = 0
    greedy_cmps = []
    for r0, r1 in zip(stock["greedy_rows"], stage2["greedy_rows"]):
        ids0 = r0["gen_ids"]
        ids1 = r1["gen_ids"]
        same = ids0 == ids1
        if same:
            exact_matches += 1
        common = 0
        for a, b in zip(ids0, ids1):
            if a != b:
                break
            common += 1
        greedy_cmps.append({
            "idx": r0["idx"],
            "category": r0["category"],
            "exact_match": same,
            "common_prefix": common,
            "len_stock": len(ids0),
            "len_stage2": len(ids1),
            "stock_tok_s": r0["tok_s"],
            "stage2_tok_s": r1["tok_s"],
        })

    # Strip gen_ids before saving compact summary
    for row in stock["greedy_rows"]:
        row.pop("gen_ids", None)
    for row in stage2["greedy_rows"]:
        row.pop("gen_ids", None)

    report = {
        "stock": stock,
        "stage2": stage2,
        "sampled_speedup_pct": 100.0 * (stage2["sampled_overall_tok_s"] / stock["sampled_overall_tok_s"] - 1.0),
        "greedy_speedup_pct": 100.0 * (stage2["greedy_overall_tok_s"] / stock["greedy_overall_tok_s"] - 1.0),
        "greedy_exact_matches": f"{exact_matches}/{len(greedy_cmps)}",
        "greedy_comparisons": greedy_cmps,
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2))

    print("\n================ FINAL HELD-OUT A/B SUMMARY ================", flush=True)
    print(
        f"Sampled (20 held-out prompts, T=1.0 top_p=0.95): "
        f"Stock = {stock['sampled_overall_tok_s']:.2f} tok/s -> "
        f"Stage2 = {stage2['sampled_overall_tok_s']:.2f} tok/s "
        f"({report['sampled_speedup_pct']:+.2f}%)",
        flush=True,
    )
    for cat in sorted(stock["sampled_by_category"].keys()):
        s0 = stock["sampled_by_category"][cat]["tok_s"]
        s1 = stage2["sampled_by_category"][cat]["tok_s"]
        pct = 100.0 * (s1 / s0 - 1.0)
        print(f"  Category [{cat:12s}]: {s0:6.2f} -> {s1:6.2f} tok/s ({pct:+.2f}%)", flush=True)
    print(
        f"Greedy  (8 held-out prompts, T=0.0):             "
        f"Stock = {stock['greedy_overall_tok_s']:.2f} tok/s -> "
        f"Stage2 = {stage2['greedy_overall_tok_s']:.2f} tok/s "
        f"({report['greedy_speedup_pct']:+.2f}%) | exact_id_match={report['greedy_exact_matches']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
