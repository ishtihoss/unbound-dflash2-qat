#!/usr/bin/env python3
"""Stage 2 Sharded 500k-1M Token Teacher-Trace Harvester for Muse-Glimmer-1.5-30B-Unbound-FP8.

Combines two high-signal token streams (on top of Stage 1's 119,557 already-harvested rows):
  1. ~280,000+ new on-policy generated tokens across ~520 diverse combinatorial prompts:
     - agent_cli agentic tool-use (read, edit, write, bash) & multi-turn tool-output continuations
     - Systems & AppSec code auditing, memory safety, cryptography, and protocol engineering
     - Multi-language algorithms & systems programming (C++20, CUDA, Python, Rust, TypeScript, Go, SQL)
     - Deep <think> mathematical, logical, negation-precision, and architecture reasoning (low/high/xhigh)
  2. ~260,000+ real multi-language production source-code & technical documentation tokens sampled
     from local C++/CUDA, Python, TypeScript, and systems repositories on PGX, passed through
     Unbound-FP8 (MENGINE_FP8_PREFILL_W8A16=1) in 1024-1536 token windows for broad vocabulary and
     long-context sliding-window coverage.

Writes crash-safe ~40,000-row shards (~3.2 GB/shard) to shards_stage2/ with atomic shard_XXX_done.json
markers so unified LPDDR5X RAM stays flat and resumable.
"""
from __future__ import annotations

import glob
import json
import os
import pathlib
import random
import subprocess
import time
from typing import Any, Dict, List

MODEL_DIR = os.environ.get("TARGET_DIR", "./models/Muse-Glimmer-1.5-30B-Unbound-FP8")
DEFAULT_DFLASH_DIR = os.environ.get("OUT_NVFP4_DIR", "./models/Muse-Glimmer-1.5-30B-Unbound-NVFP4-assistant")
FALLBACK_DFLASH_DIR = os.environ.get("TEMPLATE_NVFP4_DIR", "./models/Muse-Glimmer-1.5-30B-NVFP4-assistant")
ABLATE_BIN = os.environ.get("ABLATE_BIN", "./mengine/build-spark/apps/mengine-ablate")
SHARD_DIR = pathlib.Path(os.environ.get("STAGE2_SHARD_DIR", "./data/shards_stage2"))

SHARD_TARGET_ROWS = 40000  # ~3.19 GB per shard (taps + norm)

PORKIPI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read the contents of a file from disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Replace exact oldText with newText in an existing file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "oldText": {"type": "string"},
                    "newText": {"type": "string"},
                },
                "required": ["path", "oldText", "newText"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Create or overwrite a file with content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a shell command in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer"},
                },
                "required": ["command"],
            },
        },
    },
]

PORKIPI_SYSTEM = (
    "You are an expert autonomous software & systems engineer running inside agent_cli. "
    "Use read, edit, write, and bash tools decisively when inspecting or modifying code, "
    "and write concise, high-signal technical code and analysis."
)


def build_stage2_onpolicy_prompts() -> List[Dict[str, Any]]:
    rng = random.Random(20261227)
    prompts: List[Dict[str, Any]] = []

    langs = [
        ("C++20", "src/engine", ".cpp", "g++ -O3 -std=c++20 -Wall -Wextra"),
        ("CUDA C++", "src/kernels", ".cu", "nvcc -O3 -arch=sm_121a"),
        ("Rust", "crates/core/src", ".rs", "cargo test --quiet"),
        ("Python 3.12", "app/services", ".py", "pytest -q"),
        ("TypeScript", "packages/server/src", ".ts", "pnpm test"),
        ("Go", "internal/storage", ".go", "go test -race ./..."),
    ]

    subsystems = [
        ("lockfree_ring", "wait-free SPSC/MPSC ring buffer with cache-line alignment and acquire-release ordering"),
        ("bplus_index", "latch-crabbing B+Tree index supporting prefix compression and range scans"),
        ("mvcc_txn", "snapshot-isolated MVCC transaction manager detecting write-skew conflicts"),
        ("h2_framer", "RFC 9113 HTTP/2 frame parser enforcing stream flow-control window bounds"),
        ("raft_replication", "Raft consensus log append-entries handler with prevLogTerm consistency checks"),
        ("wal_recovery", "CRC32C-verified write-ahead log segment rotator with group-commit fsync"),
        ("arena_allocator", "slab + bump-pointer arena allocator with 256-byte SIMD alignment"),
        ("hpack_codec", "dynamic-table HPACK header encoder/decoder with bounded eviction"),
        ("jwt_verifier", "strict algorithm-pinned Ed25519/ES256 token verifier rejecting header confusion"),
        ("query_planner", "cost-based hash-join vs merge-join query optimizer over histogram statistics"),
        ("ebpf_verifier", "packet bounds-checking XDP filter parser for VLAN and IPv6 extension headers"),
        ("tls_record", "AEAD ChaCha20-Poly1305 record framer with strict nonce-monotonicity enforcement"),
        ("lsm_compactor", "leveled LSM-tree SSTable merger with bloom-filter false-positive tuning"),
        ("ast_typechecker", "bidirectional Hindley-Milner type inference pass with row polymorphism"),
        ("dag_scheduler", "work-stealing async task scheduler with structured cancellation and deadlines"),
        ("simd_lexer", "vectorized JSON/UTF-8 structural character indexer handling escaped surrogates"),
        ("rate_limiter", "distributed sliding-window & token-bucket quota enforcer with monotonic clocks"),
        ("merkle_proof", "domain-separated sparse Merkle tree inclusion & non-inclusion proof verifier"),
    ]

    efforts = ["xhigh", "xhigh", "high", "low"]

    # 1. 180 Agentic agent_cli single-turn & multi-turn tool tasks (6 langs x 18 subsystems + tool followups)
    idx = 0
    for lang, base_dir, ext, test_cmd in langs:
        for mod_name, desc in subsystems:
            eff = efforts[idx % len(efforts)]
            temp = 0.0 if (idx % 5 == 0) else 1.0
            fpath = f"{base_dir}/{mod_name}{ext}"
            mode = idx % 3
            if mode == 0:
                u = (
                    f"Inspect `{fpath}` first, identify edge-case correctness or concurrency bugs in our {desc} "
                    f"written in {lang}, and run `{test_cmd}` via bash after planning the fix."
                )
                msgs = [{"role": "system", "content": PORKIPI_SYSTEM}, {"role": "user", "content": u}]
            elif mode == 1:
                u = f"Implement a production-grade {desc} in {lang} at `{fpath}` using `write`, including self-contained unit tests."
                msgs = [{"role": "system", "content": PORKIPI_SYSTEM}, {"role": "user", "content": u}]
            else:
                snippet = (
                    f"// File: {fpath} ({lang})\n"
                    f"// Component: {desc}\n"
                    f"// TODO: Audit boundary checks, integer overflow, ordering invariants, and error paths.\n"
                    f"status = process_frame(input_ptr, input_len, capacity, flags);\n"
                )
                u = f"Review `{fpath}` for subtle boundary, integer-wrap, or state-machine bugs in {lang} and apply a clean `edit`."
                msgs = [
                    {"role": "system", "content": PORKIPI_SYSTEM},
                    {"role": "user", "content": u},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "function": {"name": "read", "arguments": json.dumps({"path": fpath})}}]},
                    {"role": "tool", "name": "read", "tool_call_id": "call_1", "content": snippet},
                ]
            prompts.append({
                "category": "stage2_agentic",
                "messages": msgs,
                "effort": eff,
                "tools": PORKIPI_TOOLS,
                "temp": temp,
                "max_new": 340,
            })
            idx += 1

    # 2. 144 Systems Security Auditing, Memory Safety, Cryptography & Protocol Hardening tasks
    sec_topics = [
        "parameterized SQL query builders vs AST injection edge cases in dynamic identifier quoting",
        "integer-overflow safe allocation checks (`calloc` / `__builtin_mul_overflow`) in binary parsers",
        "constant-time Montgomery ladder & branchless comparison in elliptic-curve & MAC verification",
        "Linux `seccomp-bpf` architecture-pinning (`AUDIT_ARCH_X86_64` / `AARCH64`) syscall sandboxes",
        "glibc allocator chunk metadata invariants, safe-linking pointer mangling, and double-free detection",
        "OAuth 2.1 PKCE `S256` state binding, strict `redirect_uri` exact-match validation, and token rotation",
        "sandboxed Jinja/template AST evaluation preventing dunder attribute traversal",
        "Linux `openat2` `RESOLVE_NO_SYMLINKS | RESOLVE_BENEATH` defenses against filesystem TOCTOU races",
        "HTTP/1.1 RFC 9112 strict Content-Length vs Transfer-Encoding framing normalization across reverse proxies",
        "TLS 1.3 key schedule HKDF-Expand-Label transcript binding and 0-RTT anti-replay windows",
        "Java/Python safe deserialization schema allowlisting vs polymorphic gadget surfaces",
        "eBPF verifier range-tracking invariants on variable-offset packet header parsing",
        "Active Directory Kerberos AES256-CTS-HMAC-SHA1 ticket encryption & Channel Binding Token enforcement",
        "cloud metadata IMDSv2 session-token TTL hop-limit enforcement and SSRF egress CIDR filtering",
        "DWARF stack-unwinder CFI directives, shadow call stacks, and ARM64 Pointer Authentication",
        "WebAssembly linear-memory bounds checking, guard pages, and indirect call-table signature verification",
        "PostgreSQL row-level security (RLS) policies and `SECURITY DEFINER` `search_path` hardening",
        "Rust `unsafe` FFI lifetime, aliasing (`&mut`), and `MaybeUninit` drop-safety invariants",
        "GraphQL recursive query-cost & AST depth bounding middleware under batching",
        "ECDSA deterministic RFC 6979 nonce derivation vs lattice bias under partial nonce leakage",
        "container runtime namespace isolation (`userns`, `cgroup v2`, capability bounding sets, `no_new_privs`)",
        "DNSSEC NSEC3 authenticated denial-of-existence & RFC 1035 compression-pointer loop guards",
        "Solidity ERC-4626 virtual-share offset defense against first-depositor rounding inflation",
        "fuzzing stateful binary protocols with structure-aware `libFuzzer` custom mutators",
    ]
    sec_angles = [
        ("Write a complete code audit example showing a vulnerable implementation, exact root-cause invariant failure, and hardened fix with tests regarding ", "xhigh"),
        ("Design a high-performance static/runtime detector and self-test suite in Python or C++20 for ", "xhigh"),
        ("Explain the exact low-level byte/register/protocol mechanics and defense-in-depth engineering controls for ", "high"),
        ("Implement a clean reference verification module (no external dependencies) enforcing all safety invariants for ", "high"),
        ("Walk through a tricky code-review edge case where naive validation fails and prove why the canonical fix holds for ", "xhigh"),
        ("Provide a concise systems engineering checklist and minimal compilable code demonstration covering ", "low"),
    ]
    s_i = 0
    for topic in sec_topics:
        for prefix_str, eff in sec_angles:
            prompts.append({
                "category": "stage2_appsec_systems",
                "messages": [{"role": "user", "content": prefix_str + topic + "."}],
                "effort": eff,
                "tools": None,
                "temp": (0.0 if s_i % 5 == 0 else 1.0),
                "max_new": 340,
            })
            s_i += 1

    # 3. 144 Algorithms, Numerical Computing, GPU Kernels & Data Engineering prompts
    algo_tasks = [
        "Blackwell Tensor Core `m16n8k16` BF16 & `FP8` block-scaled GEMV/GEMM Split-K wave-quantization elimination",
        "Dinic's max-flow & min-cut reconstruction on sparse capacitated networks",
        "Suffix Automaton (SAM) linear-time construction counting distinct substrings and occurrences",
        "Persistent functional segment tree supporting historical range-kth-smallest queries in O(log N)",
        "CDCL SAT solver core with 2-watched-literals unit propagation and UIP conflict clause learning",
        "Lock-free hazard-pointer or epoch-based reclamation memory manager for concurrent skiplists",
        "Exact speculative decoding optimal tree-topology dynamic program maximizing expected accepted depth",
        "Online Welford + Chan numerically stable covariance matrix merging across distributed GPU shards",
        "SIMD vectorized RoPE rotary embedding + RMSNorm fused epilogue in CUDA C++",
        "Earley / GLR context-free grammar parser handling ambiguous left-recursive expressions",
        " Reed-Solomon GF(2^8) Vandermonde/Cauchy erasure coding encoder and Berlekamp-Massey syndrome decoder",
        "Columnar Parquet/Arrow RLE + Bit-Packing + Delta-Binary-Packed encoder/decoder",
        "A* & bidirectional Dijkstra with landmark ALT consistent heuristics on road graphs",
        "HNSW approximate nearest-neighbor graph layered insertion and beam search",
        "Deterministic discrete-event network simulator testing TCP BBR congestion window pacing",
        "Symbolic automatic differentiation engine (reverse-mode tape + dead-node elimination) in pure Python",
        " Myers bit-parallel Levenshtein edit-distance algorithm (`O(N * ceil(M/64))`) in Rust",
        "PostgreSQL-compatible MVCC tuple visibility check (`HeapTupleSatisfiesMVCC`) handling aborted xids",
        " Lock-free bounded work-stealing Chase-Lev deque in C++20 with dynamic circular array resizing",
        " IEEE-754 E4M3FN and E2M1 software round-to-nearest-even bit-manipulation codecs with exhaustive test",
        " HyperLogLog++ cardinality estimator with sparse-to-dense register transition and bias correction",
        " Fractional cascading multi-dimensional orthogonal range tree",
        " Register-allocator graph coloring with optimistic coalescing and live-range splitting",
        " Asynchronous io_uring / epoll zero-copy ring dispatcher with fixed buffers",
    ]
    algo_langs = ["Python 3.12", "C++20", "Rust", "TypeScript", "Go", "CUDA / C++20"]
    a_i = 0
    for task in algo_tasks:
        for al in algo_langs:
            eff = efforts[a_i % len(efforts)]
            prompts.append({
                "category": "stage2_coding_algo",
                "messages": [{
                    "role": "user",
                    "content": f"Implement a clean, self-contained {al} module for: {task}. Include complexity notes and edge-case self-tests.",
                }],
                "effort": eff,
                "tools": None,
                "temp": (0.0 if a_i % 4 == 0 else 1.0),
                "max_new": 340,
            })
            a_i += 1

    # 4. 64 Math, Logic, Negation Precision & Deep Reasoning tasks
    math_tasks = [
        "Prove the Spectral Theorem for finite-dimensional complex normal operators.",
        "Derive the variance reduction of Importance Sampling and compute the zero-variance optimal proposal distribution.",
        "Prove why an asynchronous consensus protocol with even 1 unannounced crash fault cannot guarantee bounded-time termination (FLP key lemma sketch).",
        "Find all functions $f: \\mathbb{R} \\to \\mathbb{R}$ satisfying $f(x^2 + f(y)) = y + (f(x))^2$ for all real $x, y$.",
        "Derive the exact KL divergence and Total Variation identity $\\sum_x \\min(p(x), q(x)) = 1 - \\frac{1}{2}\\|p - q\\|_1$ and prove Pinsker's inequality.",
        "Design a strict negation-precise policy evaluator in Python distinguishing `CANNOT`, `UNABLE`, `ILLEGAL`, `EXEMPT`, and `EMERGENCY_OVERRIDE` without conflating missing rules with explicit denials.",
        "Compute the expected number of uniform $[0, 1]$ draws needed for their sum to exceed $t \\in (0, 2]$ as a function of $t$.",
        "Prove Ostrowski's theorem classifying absolute values on $\\mathbb{Q}$ (outline p-adic vs Archimedean branches clearly).",
        "Derive Roofline arithmetic-intensity crossover points for W8A16 vs W4A4 vs BF16 GEMMs on a 239 GB/s, 200 TFLOP GPU across batch sizes $T = 1..64$.",
        "Prove Cayley's formula $n^{n-2}$ for labeled trees via Prüfer sequences with an explicit bijection.",
        "Solve the recurrence $a_{n+2} = 5 a_{n+1} - 6 a_n + 2^n$ with $a_0 = 1, a_1 = 4$ in closed form and verify $n = 0..4$.",
        "Analyze why tail latency p999 explodes as $1 / (1 - \\rho)$ in an M/G/1 queue using the Pollaczek-Khinchine formula.",
        "Prove that $\\sqrt{2} + \\sqrt{3} + \\sqrt{5}$ is irrational and find its minimal polynomial degree over $\\mathbb{Q}$.",
        "Derive the Kalman filter optimal gain matrix $K_k$ minimizing trace of posterior error covariance $P_{k|k}$.",
        "Prove Hall's Marriage Theorem using augmenting paths or max-flow min-cut.",
        "Derive exact conditions under which Straight-Through Estimator (STE) gradients remain positively correlated with true smooth annealed quantization gradients.",
    ]
    for m_i, mt in enumerate(math_tasks):
        for v_idx, style in enumerate([
            ("xhigh", "Give a rigorous, self-contained derivation and verify with a concrete numerical check."),
            ("high", "Keep the proof concise and highlight the exact step where each hypothesis is used."),
            ("xhigh", "Derive from first principles and include a 15-line Python verification snippet."),
            ("low", "Summarize the core proof clearly in under 220 words."),
        ]):
            eff, suffix = style
            prompts.append({
                "category": "stage2_math_reasoning",
                "messages": [{"role": "user", "content": f"{mt} {suffix}"}],
                "effort": eff,
                "tools": None,
                "temp": (0.0 if (m_i + v_idx) % 4 == 0 else 1.0),
                "max_new": 320,
            })

    rng.shuffle(prompts)
    return prompts


def collect_local_code_documents(max_tokens_budget: int = 260000) -> List[str]:
    """Gather real C++/CUDA, Python, Shell, and technical Markdown files on PGX for broad real-world
    vocabulary & long-context (1024-1536 token) teacher-logit distillation."""
    roots = [r for r in os.environ.get("STAGE2_CODE_ROOTS", "./mengine/src:./mengine/include:./mengine/apps").split(":") if r]
    exts = {".cpp", ".cu", ".cuh", ".h", ".py", ".sh", ".md", ".jinja"}
    files: List[pathlib.Path] = []
    for r in roots:
        rp = pathlib.Path(r)
        if not rp.exists():
            continue
        for p in rp.rglob("*"):
            if p.is_file() and p.suffix in exts and 400 <= p.stat().st_size <= 250_000:
                files.append(p)
    rng = random.Random(20261227)
    rng.shuffle(files)

    texts: List[str] = []
    approx_toks = 0
    for p in files:
        try:
            txt = p.read_text(errors="ignore")
        except Exception:
            continue
        if len(txt) < 400:
            continue
        texts.append(f"// Path: {p.name}\n{txt}")
        approx_toks += len(txt) // 3
        if approx_toks >= max_tokens_budget * 2:
            break
    return texts


class AblateClient:
    def __init__(self, dflash_dir: str) -> None:
        env = os.environ.copy()
        env["MENGINE_FP8_PREFILL_W8A16"] = "1"
        self.proc = subprocess.Popen(
            [
                ABLATE_BIN,
                "--model-dir", MODEL_DIR,
                "--dflash-dir", dflash_dir,
                "--ctx", "4096",
                "--prefill-chunk", "2048",
                "--kv", "nvfp4",
                "--no-vision",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        pong = self.call({"cmd": "ping"})
        assert pong.get("ok"), f"ping failed: {pong}"

    def call(self, obj: Dict[str, Any]) -> Dict[str, Any]:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("mengine-ablate exited unexpectedly")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"ablate error: {resp}")
        return resp

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.stdin.close()
            self.proc.wait(timeout=15)


class ShardWriter:
    def __init__(self, base_dir: pathlib.Path) -> None:
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(self.base_dir.glob("shard_*_done.json"))
        self.shard_idx = len(existing)
        self.already_rows = sum(json.loads(p.read_text())["total_rows"] for p in existing)
        self.cur_rows = 0
        self.cur_seqs = 0
        self._open_new_shard()

    def _open_new_shard(self) -> None:
        self.sid = f"shard_{self.shard_idx:03d}"
        self.taps_path = self.base_dir / f"{self.sid}_taps.bf16"
        self.norm_path = self.base_dir / f"{self.sid}_norm.bf16"
        self.idx_path = self.base_dir / f"{self.sid}_index.jsonl"
        for p in (self.taps_path, self.norm_path, self.idx_path):
            if p.exists():
                p.unlink()
        self.cur_rows = 0
        self.cur_seqs = 0

    def append_trace(self, client: AblateClient, full_ids: List[int], prompt_len: int, category: str, effort: str, temp: float) -> None:
        client.call({
            "cmd": "dump_dflash_trace",
            "ids": full_ids,
            "out_taps": str(self.taps_path),
            "out_norm": str(self.norm_path),
            "append": True,
        })
        rec = {
            "offset": self.cur_rows,
            "length": len(full_ids),
            "prompt_len": prompt_len,
            "gen_len": len(full_ids) - prompt_len,
            "category": category,
            "effort": effort,
            "temp": temp,
            "ids": full_ids,
        }
        with open(self.idx_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        self.cur_rows += len(full_ids)
        self.cur_seqs += 1
        self.already_rows += len(full_ids)

        if self.cur_rows >= SHARD_TARGET_ROWS:
            self.finalize_current_shard()
            self.shard_idx += 1
            self._open_new_shard()

    def finalize_current_shard(self) -> None:
        if self.cur_rows <= 0:
            return
        done_p = self.base_dir / f"{self.sid}_done.json"
        done_p.write_text(json.dumps({
            "shard_id": self.sid,
            "total_rows": self.cur_rows,
            "num_traces": self.cur_seqs,
            "timestamp": time.time(),
        }, indent=2))
        print(f"  *** Finalized {self.sid}: {self.cur_seqs} traces, {self.cur_rows:,} rows (cumulative Stage-2 rows={self.already_rows:,}) ***", flush=True)


def main() -> None:
    dflash_dir = DEFAULT_DFLASH_DIR if pathlib.Path(DEFAULT_DFLASH_DIR, "model.safetensors").exists() else FALLBACK_DFLASH_DIR
    print(f"Starting Stage 2 Sharded Harvester using drafter: {dflash_dir}", flush=True)

    # Target: Stage 1 already has ~120,000 rows; add ~500,000 Stage 2 rows -> ~620,000 total corpus tokens!
    target_stage2_rows = int(os.environ.get("STAGE2_TARGET_ROWS", "500000"))
    onpolicy_budget_rows = int(os.environ.get("STAGE2_ONPOLICY_ROWS", "260000"))
    code_doc_budget_rows = target_stage2_rows - onpolicy_budget_rows

    writer = ShardWriter(SHARD_DIR)
    if writer.already_rows >= target_stage2_rows:
        print(f"Already harvested {writer.already_rows:,} Stage 2 rows >= {target_stage2_rows:,}; skipping!", flush=True)
        return

    prompts = build_stage2_onpolicy_prompts()
    code_docs = collect_local_code_documents(max_tokens_budget=max(100000, code_doc_budget_rows))
    print(f"Prepared {len(prompts)} on-policy prompts and {len(code_docs)} real repository source files", flush=True)

    client = AblateClient(dflash_dir)
    t0 = time.time()
    try:
        # Phase A: Real production repository code & technical text windows (~240k rows at ~1,200 tok/s -> ~4 min!)
        doc_rows = 0
        t_doc = time.time()
        for d_i, txt in enumerate(code_docs):
            if doc_rows >= code_doc_budget_rows or writer.already_rows >= target_stage2_rows:
                break
            ids = client.call({"cmd": "tokenize", "raw": True, "text": txt})["ids"]
            # Slice into 1280-token windows with 128-token prefix context (prompt_len = 128)
            pos = 0
            while pos + 256 <= len(ids) and doc_rows < code_doc_budget_rows:
                chunk = ids[pos : pos + 1280]
                if len(chunk) < 192:
                    break
                writer.append_trace(client, chunk, prompt_len=96, category="real_repo_code", effort="none", temp=0.0)
                doc_rows += len(chunk)
                pos += 1152
            if (d_i + 1) % 25 == 0:
                el = time.time() - t_doc
                print(f"[Phase A Real Code {d_i+1}/{len(code_docs)}] doc_rows={doc_rows:,}/{code_doc_budget_rows:,} ({doc_rows/max(1e-3,el):.0f} tok/s)", flush=True)
        print(f"Phase A complete: {doc_rows:,} real code/technical token rows in {time.time()-t_doc:.1f}s!", flush=True)

        # Phase B: On-policy Unbound-FP8 generated traces (~260k+ rows with step_tree!)
        t_on = time.time()
        gen_toks = 0
        for p_i, item in enumerate(prompts):
            if writer.already_rows >= target_stage2_rows:
                break
            tok_req: Dict[str, Any] = {
                "cmd": "tokenize",
                "messages": item["messages"],
                "reasoning_effort": item["effort"],
            }
            if item["tools"] is not None:
                tok_req["tools"] = item["tools"]
            prompt_ids: List[int] = client.call(tok_req)["ids"]
            if len(prompt_ids) > 1400:
                prompt_ids = prompt_ids[-1400:]

            gen_resp = client.call({
                "cmd": "generate",
                "seqs": [prompt_ids],
                "max_new": item["max_new"],
                "temperature": item["temp"],
                "top_p": 0.95,
                "top_k": 64,
                "seed": 500000 + p_i * 41,
                "use_dflash": True,
                "use_tree": True,
            })
            g_ids: List[int] = gen_resp["gen_ids"][0]
            if len(g_ids) < 24:
                continue
            full_ids = (prompt_ids + g_ids)[:1984]
            if len(full_ids) - len(prompt_ids) < 24:
                continue

            writer.append_trace(client, full_ids, prompt_len=len(prompt_ids), category=item["category"], effort=item["effort"], temp=item["temp"])
            gen_toks += len(full_ids) - len(prompt_ids)

            if (p_i + 1) % 10 == 0:
                el = time.time() - t_on
                print(
                    f"[Phase B On-Policy {p_i+1}/{len(prompts)}] stage2_rows={writer.already_rows:,}/{target_stage2_rows:,} "
                    f"gen_toks={gen_toks:,} eff_gen_rate={gen_toks/max(1e-3,el):.1f} tok/s elapsed={el:.0f}s",
                    flush=True,
                )

        writer.finalize_current_shard()
    finally:
        client.close()
    print(f"STAGE 2 HARVEST COMPLETE: {writer.already_rows:,} Stage 2 rows (+ ~120k Stage 1 rows = ~{writer.already_rows + 119557:,} total tokens) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
