#!/usr/bin/env python3
"""Evaluate Dynamic 32-Node (and 24-Node) Verify Tree on the 20 strictly held-out validation prompts
and compare directly against the saved 16-node fixed-tree Stage-2 report (/tmp/ab_val20_report.json).
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
from typing import Any, Dict, List

ABLATE_BIN = os.environ.get("ABLATE_BIN", "./mengine/build-spark/apps/mengine-ablate")
TARGET_DIR = os.environ.get("TARGET_DIR", "./models/Muse-Glimmer-1.5-30B-Unbound-FP8")
STAGE2_DFLASH = os.environ.get("STAGE2_DFLASH", "./models/Muse-Glimmer-1.5-30B-Unbound-NVFP4-assistant")
VAL_INDEX = pathlib.Path(os.environ.get("VAL_INDEX", "./data/stage1_dataset/val_index.jsonl"))
PREV_REPORT = pathlib.Path(os.environ.get("PREV_REPORT", "./ab_val20_report.json"))
OUT_REPORT = pathlib.Path(os.environ.get("OUT_REPORT", "./tree32_val20_report.json"))


def eval_width(tree_width: int, records: List[Dict[str, Any]]) -> Dict[str, Any]:
    label = f"dyn_tree{tree_width}_stage2"
    print(f"\n=== Evaluating {label} (MENGINE_TREE_WIDTH={tree_width}) ===", flush=True)
    env = os.environ.copy()
    env["MENGINE_TREE_WIDTH"] = str(tree_width)
    proc = subprocess.Popen(
        [
            ABLATE_BIN,
            "--model-dir", TARGET_DIR,
            "--dflash-dir", STAGE2_DFLASH,
            "--ctx", "32768",
            "--no-vision",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        text=True,
        bufsize=1,
        env=env,
    )

    def call(req: Dict[str, Any]) -> Dict[str, Any]:
        assert proc.stdin and proc.stdout
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
        ln = proc.stdout.readline()
        if not ln:
            raise RuntimeError("EOF")
        r = json.loads(ln)
        if not r.get("ok"):
            raise RuntimeError(f"err: {r}")
        return r

    try:
        call({"cmd": "ping"})
        warm_ids = records[0]["ids"][: records[0]["prompt_len"]]
        call({"cmd": "generate", "seqs": [warm_ids], "max_new": 64, "temperature": 0.0, "use_dflash": True, "use_tree": True, "draft_k": 15})
        call({"cmd": "generate", "seqs": [warm_ids], "max_new": 64, "temperature": 1.0, "top_p": 0.95, "top_k": 64, "seed": 777, "use_dflash": True, "use_tree": True, "draft_k": 15})

        by_cat: Dict[str, Dict[str, float]] = {}
        tot_toks = 0
        tot_secs = 0.0
        rows = []
        for idx, rec in enumerate(records):
            cat = rec.get("category") or rec.get("domain") or "general"
            p_ids = rec["ids"][: rec["prompt_len"]]
            r = call({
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
            rows.append({"idx": idx, "category": cat, "tokens": ntok, "seconds": secs, "tok_s": tps})
            print(f"  [{label} sampled {idx+1:02d}/{len(records)} | {cat:17s}] {ntok:3d} tok in {secs:5.2f}s = {tps:5.2f} tok/s", flush=True)

        seen_cats: Dict[str, int] = {}
        greedy_indices: List[int] = []
        for idx, rec in enumerate(records):
            cat = rec.get("category") or rec.get("domain") or "general"
            if seen_cats.get(cat, 0) < 1 and len(greedy_indices) < 4:
                seen_cats[cat] = 1
                greedy_indices.append(idx)

        g_toks = 0
        g_secs = 0.0
        g_rows = []
        for idx in greedy_indices:
            rec = records[idx]
            cat = rec.get("category") or rec.get("domain") or "general"
            p_ids = rec["ids"][: rec["prompt_len"]]
            r = call({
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
            g_rows.append({"idx": idx, "category": cat, "tokens": ntok, "seconds": secs, "tok_s": tps})
            print(f"  [{label} greedy  idx={idx:02d} | {cat:17s}] {ntok:3d} tok in {secs:5.2f}s = {tps:5.2f} tok/s", flush=True)

        return {
            "label": label,
            "tree_width": tree_width,
            "sampled_overall_tok_s": tot_toks / max(1e-9, tot_secs),
            "sampled_by_category": {
                k: {"count": int(v["count"]), "tokens": int(v["tokens"]), "seconds": v["seconds"], "tok_s": v["tokens"] / max(1e-9, v["seconds"])}
                for k, v in by_cat.items()
            },
            "sampled_rows": rows,
            "greedy_overall_tok_s": g_toks / max(1e-9, g_secs),
            "greedy_rows": g_rows,
        }
    finally:
        if proc.poll() is None:
            try:
                if proc.stdin:
                    proc.stdin.close()
                proc.wait(timeout=10)
            except Exception:
                proc.kill()


def main() -> None:
    records = [json.loads(ln) for ln in VAL_INDEX.read_text().splitlines() if ln.strip()]
    prev = json.loads(PREV_REPORT.read_text()) if PREV_REPORT.exists() else None

    res32 = eval_width(32, records)
    res24 = eval_width(24, records)

    out = {"tree32": res32, "tree24": res24}
    OUT_REPORT.write_text(json.dumps(out, indent=2))

    print("\n================ DYNAMIC TREE PARETO SUMMARY (20 HELD-OUT PROMPTS) ================", flush=True)
    if prev:
        s_stock = prev["stock"]["sampled_overall_tok_s"]
        s_16 = prev["stage2"]["sampled_overall_tok_s"]
        g_stock = prev["stock"]["greedy_overall_tok_s"]
        g_16 = prev["stage2"]["greedy_overall_tok_s"]
        print(f"Sampled Overall: Stock-16={s_stock:.2f} | Stage2-16={s_16:.2f} | Stage2-Dyn24={res24['sampled_overall_tok_s']:.2f} ({100*(res24['sampled_overall_tok_s']/s_16-1):+.2f}% vs 16) | Stage2-Dyn32={res32['sampled_overall_tok_s']:.2f} ({100*(res32['sampled_overall_tok_s']/s_16-1):+.2f}% vs 16)", flush=True)
        print(f"Greedy  Overall: Stock-16={g_stock:.2f} | Stage2-16={g_16:.2f} | Stage2-Dyn24={res24['greedy_overall_tok_s']:.2f} ({100*(res24['greedy_overall_tok_s']/g_16-1):+.2f}% vs 16) | Stage2-Dyn32={res32['greedy_overall_tok_s']:.2f} ({100*(res32['greedy_overall_tok_s']/g_16-1):+.2f}% vs 16)", flush=True)
        for cat in sorted(res32["sampled_by_category"].keys()):
            c_stock = prev["stock"]["sampled_by_category"][cat]["tok_s"]
            c_16 = prev["stage2"]["sampled_by_category"][cat]["tok_s"]
            c_24 = res24["sampled_by_category"][cat]["tok_s"]
            c_32 = res32["sampled_by_category"][cat]["tok_s"]
            print(f"  [{cat:17s}] Stock-16={c_stock:5.2f} | QAT-16={c_16:5.2f} | QAT-Dyn24={c_24:5.2f} | QAT-Dyn32={c_32:5.2f} tok/s ({100*(c_32/c_stock-1):+.2f}% vs Stock-16)", flush=True)


if __name__ == "__main__":
    main()
