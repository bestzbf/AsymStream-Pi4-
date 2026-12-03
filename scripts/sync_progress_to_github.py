#!/usr/bin/env python3
"""Aggregate multi-server training & evaluation progress and sync milestones to GitHub."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
SCHEDULE_MD = ROOT / "experiments_benchmark" / "MULTI_SERVER_SCHEDULE.md"
SNAP_5090 = ROOT / "experiments_benchmark" / "results" / "weidian_5090_20261202" / "summary.json"
SNAP_TIER2 = ROOT / "experiments_benchmark" / "results" / "tier2_paired_20261201" / "status_snapshot.json"
MILESTONE_STATE = ROOT / "logs" / ".github_sync_milestone.json"
LOCK_FILE = ROOT / "logs" / ".github_sync.lock"

SHARED_5090_DIRS = [
    ("gpu0", Path("/home/zbf/16t/f/zbf/shared_results/weidian-5090-gpu0")),
    ("gpu1", Path("/home/zbf/16t/f/zbf/shared_results/weidian-5090-gpu1")),
]
TIER2_DIR = ROOT / "outputs" / "tier2_paired_20261201"
LIGHT_3090_TARGETS = [
    ("sintel", "row3_masked_sim3"),
    ("sintel", "row4_hybrid_window"),
    ("sintel", "row5g_mkgauge"),
    ("bonn", "row4_hybrid_window"),
]
METRIC_KEYS = (
    "ate_rmse",
    "rpe_trans",
    "rpe_rot_deg",
    "abs_rel",
    "delta_125",
    "aj_3d",
    "apd_3d",
    "oa",
    "aj_3d_reapp",
    "survival_3d",
    "mte_3d",
    "official_aj_3d",
    "official_apd_3d",
    "official_oa",
    "official_post_query_aj_3d",
    "official_post_query_apd_3d",
    "official_post_query_oa",
    "mean_peak_vram_gib",
    "max_peak_vram_gib",
    "mean_fps",
    "oom_rate",
)


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _compact_eval_summary(path: Path) -> Optional[Dict[str, Any]]:
    data = _read_json(path)
    if not isinstance(data, dict):
        return None
    summary = data.get("summary", {})
    if isinstance(summary, list):
        summary = summary[0] if summary else {}
    per_seq = data.get("per_sequence", {})
    n_seq = len(per_seq) if isinstance(per_seq, (dict, list)) else 0
    metrics = {
        k: round(float(summary[k]), 6)
        for k in METRIC_KEYS
        if k in summary and isinstance(summary[k], (int, float))
    }
    return {
        "file": path.name,
        "run_name": data.get("run_name", path.stem),
        "num_sequences": n_seq,
        "metrics": metrics,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()[:16],
    }


def collect_tier2_status() -> Dict[str, Any]:
    status = _read_json(TIER2_DIR / "status.json") or {}
    plan = _read_json(TIER2_DIR / "plan.json") or {}
    completed_dir = TIER2_DIR / "completed"
    completed = sorted(p.stem for p in completed_dir.glob("*.json")) if completed_dir.is_dir() else []

    stereo_done = 0
    stereo_total = 293
    s_log = TIER2_DIR / "logs" / "full_cache_stereo4d_train.log"
    if s_log.is_file():
        tail = s_log.read_text(encoding="utf-8", errors="ignore")[-4000:]
        matches = re.findall(r"\[(\d+)/(\d+)\]\s+Cached\s+stereo4d_", tail)
        if matches:
            stereo_done, stereo_total = int(matches[-1][0]), int(matches[-1][1])

    train_npz = len(list((TIER2_DIR / "full" / "cache" / "train").glob("*.npz"))) if (TIER2_DIR / "full" / "cache" / "train").is_dir() else 0
    val_npz = len(list((TIER2_DIR / "full" / "cache" / "val").glob("*.npz"))) if (TIER2_DIR / "full" / "cache" / "val").is_dir() else 0

    selection = _read_json(TIER2_DIR / "selection.json")
    heldout = _read_json(TIER2_DIR / "heldout_comparison.json")
    transfer = _read_json(TIER2_DIR / "pstudio" / "transfer.json")

    return {
        "state": status.get("state", "unknown"),
        "stage": status.get("stage", "unknown"),
        "updated_utc": status.get("utc"),
        "resume_at_local": status.get("resume_at_local"),
        "resume_at_utc": status.get("resume_at_utc"),
        "completed_stages": completed,
        "full_cache_train_npz": train_npz,
        "full_cache_val_npz": val_npz,
        "stereo4d_cache_progress": f"{stereo_done}/{stereo_total}",
        "stereo4d_done": stereo_done,
        "stereo4d_total": stereo_total,
        "arms": plan.get("arms", []),
        "full_epochs": plan.get("full_epochs", 30),
        "selection": selection,
        "heldout_selected_arm": heldout.get("selected_arm") if isinstance(heldout, dict) else None,
        "heldout_reused_teacher": heldout.get("reused_teacher") if isinstance(heldout, dict) else None,
        "heldout_paired_means": (
            {k: round(float(v["mean_delta"]), 6) for k, v in heldout.get("paired", {}).items() if isinstance(v, dict) and "mean_delta" in v}
            if isinstance(heldout, dict)
            else None
        ),
        "pstudio_transfer_status": transfer.get("status") if isinstance(transfer, dict) else None,
    }


def collect_5090_completed() -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {"gpu0": [], "gpu1": []}
    for label, base in SHARED_5090_DIRS:
        if not base.is_dir():
            continue
        for jf in sorted(base.rglob("*_results.json")):
            entry = _compact_eval_summary(jf)
            if entry is not None:
                entry["dataset"] = jf.parent.name
                out[label].append(entry)
    return out


def probe_5090_live(timeout_sec: int = 10) -> Dict[str, Any]:
    cmd = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=5",
        "weidian-5090",
        (
            "echo '===GPU===';"
            "nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader;"
            "echo '===DISK===';"
            "du -sBM /mnt/zbf ~/.conda/envs/pi4_stream ~/.cache/torch ~/.cache/huggingface ~/.triton 2>/dev/null || true;"
            "df -BG --output=used,avail,pcent / | tail -n 1;"
            "echo '===G0===';"
            "tail -n 2 /mnt/zbf/AsymStream-Pi4/logs/queue_gpu0_main.log /mnt/zbf/AsymStream-Pi4-fast/logs/queue_gpu0_fast.log 2>/dev/null || true;"
            "echo '===G1===';"
            "tail -n 2 /mnt/zbf/AsymStream-Pi4/logs/queue_gpu1_tracking.log /mnt/zbf/AsymStream-Pi4-fast/logs/queue_gpu1_fast.log 2>/dev/null || true"
        ),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
        if res.returncode != 0:
            return {"reachable": False, "error": res.stderr.strip()[:200]}
    except Exception as exc:
        return {"reachable": False, "error": str(exc)}

    sections: Dict[str, List[str]] = {}
    cur = "header"
    for line in res.stdout.splitlines():
        m = re.match(r"^===([A-Z0-9]+)===$", line.strip())
        if m:
            cur = m.group(1)
            sections[cur] = []
        else:
            sections.setdefault(cur, []).append(line.strip())

    project_mib = 0
    breakdown_gib: Dict[str, float] = {}
    disk_lines = sections.get("DISK", [])
    root_avail_gb = None
    for ln in disk_lines:
        m_du = re.match(r"^(\d+)M\s+(.+)$", ln)
        if m_du:
            mib = int(m_du.group(1))
            project_mib += mib
            breakdown_gib[m_du.group(2).strip()] = round(mib / 1024.0, 2)
        else:
            m_df = re.match(r"^(\d+)G\s+(\d+)G\s+(\d+%)$", ln)
            if m_df:
                root_avail_gb = int(m_df.group(2))

    project_gb = round(project_mib / 1024.0, 2)
    return {
        "reachable": True,
        "gpus": [ln for ln in sections.get("GPU", []) if ln],
        "project_local_nvme_gib": project_gb,
        "local_nvme_breakdown_gib": breakdown_gib,
        "local_nvme_budget_gib": 100,
        "within_100gib_budget": project_gb <= 100.0,
        "root_avail_gib": root_avail_gb,
        "gpu0_tail": [ln for ln in sections.get("G0", []) if ln],
        "gpu1_tail": [ln for ln in sections.get("G1", []) if ln],
    }


def collect_3090_light_status() -> Dict[str, Any]:
    done = []
    pending = []
    for ds, cfg in LIGHT_3090_TARGETS:
        p = ROOT / "outputs" / ds / f"{cfg}_{ds}_test_results.json"
        if p.is_file():
            entry = _compact_eval_summary(p)
            if entry:
                entry["dataset"] = ds
                done.append(entry)
        else:
            pending.append(f"{cfg}:{ds}")
    return {"completed": done, "pending": pending}


def build_milestone_fingerprint(
    tier2: Dict[str, Any],
    res_5090: Dict[str, List[Dict[str, Any]]],
    light_3090: Dict[str, Any],
) -> Tuple[str, str]:
    """Return (sha256, short_summary) capturing ONLY meaningful completed milestones."""
    stereo_bucket = (int(tier2.get("stereo4d_done", 0)) // 100) * 100
    payload = {
        "tier2_state": tier2.get("state"),
        "tier2_completed": tier2.get("completed_stages", []),
        "tier2_stereo_bucket": stereo_bucket,
        "tier2_selection": (tier2.get("selection") or {}).get("arm") if isinstance(tier2.get("selection"), dict) else None,
        "tier2_heldout": tier2.get("heldout_selected_arm"),
        "tier2_transfer": tier2.get("pstudio_transfer_status"),
        "5090_gpu0": [(x["dataset"], x["file"], x["sha256"]) for x in res_5090.get("gpu0", [])],
        "5090_gpu1": [(x["dataset"], x["file"], x["sha256"]) for x in res_5090.get("gpu1", [])],
        "3090_light": [(x["dataset"], x["file"], x["sha256"]) for x in light_3090.get("completed", [])],
    }
    raw = json.dumps(payload, sort_keys=True)
    fp = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    n5090 = len(payload["5090_gpu0"]) + len(payload["5090_gpu1"])
    n_t2 = len(payload["tier2_completed"])
    n_lt = len(payload["3090_light"])
    label = f"tier2_stages={n_t2}, stereo4d={tier2.get('stereo4d_cache_progress')}, 5090_done={n5090}, 3090_light={n_lt}/{len(LIGHT_3090_TARGETS)}"
    return fp, label


def render_schedule_markdown(
    now_utc: str,
    tier2: Dict[str, Any],
    res_5090: Dict[str, List[Dict[str, Any]]],
    live_5090: Dict[str, Any],
    light_3090: Dict[str, Any],
) -> str:
    lines: List[str] = [
        "# Multi-Server Training & Evaluation Schedule (Live Sync)",
        "",
        f"Last synced (UTC): `{now_utc}`  ",
        "Auto-generated by `scripts/sync_progress_to_github.py` to keep **B200**, **weidian-5090 (2× RTX 5090)**, and **zbf-3090 (1× RTX 3090)** strictly zero-duplication.",
        "",
        "## 1. Zero-Duplication Server Allocation & Disk Policy",
        "",
        "| Server / GPU | Role | Assigned Queue | Local Storage Policy |",
        "| --- | --- | --- | --- |",
        "| **weidian-5090 GPU 0** (RTX 5090 32G) | `<= 28 GiB` Main Ablations, Oxford/TUM-Long Tuning & Route B Train | 1) `row5g:pstudio (156)` + Route A Diag (`row5g_no_gcr`, `row5g_no_asym_kv`, `row5i_no_gcr_loop_pgo_only`)<br>2) **Route B**: Train `LatentRecurrentCrossChunkAdapter` (~14 GiB) + eval `row7a/7b`<br>3) **`Oxford Christ Church-05` (`7.6 GiB`!) & `TUM Long` (`5.5 GiB`!) `Row 5i-v2 / 7a / 7b` tuning** (once staged to 5.2 TB NAS) | **Strict `< 100 GiB` local NVMe cap**; all datasets, caches, memmap scratch, checkpoints & outputs live on 5.2 TB NAS `/media/f/zbf/` |",
        "| **weidian-5090 GPU 1** (RTX 5090 32G) | `<= 28 GiB` Row 5i Regression, Parallel Oxford & Tier-2 Transfer | 1) `row5g_focal_surface:pstudio (156)` + `Row 5i` (`sintel`, `tum_dynamics`, `bonn`, `pointodyssey`)<br>2) Parallel `Oxford / TUM Long` routes, Route B sweep, & 3090 Tier-2 zero-shot `minival` eval | Same `< 100 GiB` local NVMe cap (shared host, 251 GiB RAM) |",
        "| **zbf-3090** (RTX 3090 24G) | `<= 20 GiB` Tier-2 v2 Training + NAS Staging → Light Compute | Active: `tier2_paired_20261201` (3×30-epoch paired SSM + heldout test); NAS staging (`pointodyssey/train` 24-seq DONE)<br>Next: `run_3090_light_tasks.sh` (~12 min), `Row 5i-v2/7b + Tier-2` fusion, download `TUM Long` to NAS | Local `/mnt/data` + 16T NAS `/home/zbf/16t/f/zbf/` |",
        "| **B200** (Run:ai 180G) | **`> 30 GiB` High-VRAM Baselines & Final Official Scale-Up ONLY** | **ONLY tasks that OOM on 32 GB**: `pi4-joint` (`43–178 GiB`), `Stable3R-full` (`174 GiB`), `Stable3R-bounded` long (`38–44 GiB`), `StreamVGGT / PAGE-4D / MonST3R / CUT3R / omega-*` (`35–177 GiB`), future high-VRAM baselines, and **one-shot final winning-model 10-route Oxford run** (NO `<24 GiB` iterative tuning!) | B200 workspace |",
        "",
        "## 2. `weidian-5090` Local NVMe Budget Audit (Hard Cap: 100 GiB)",
        "",
    ]
    if live_5090.get("reachable"):
        used = live_5090["project_local_nvme_gib"]
        avail = live_5090.get("root_avail_gib")
        status_tag = "PASS" if live_5090.get("within_100gib_budget") else "EXCEEDED"
        breakdown = live_5090.get("local_nvme_breakdown_gib", {})
        bd_str = ", ".join(f"`{k}`={v:.2f} GiB" for k, v in breakdown.items()) if breakdown else "n/a"
        lines.extend([
            f"- **Project local NVMe footprint** (`/mnt/zbf` + `pi4_stream` env + local caches): **`{used:.2f} GiB` / `100 GiB`** (`{status_tag}`)",
            f"- **Directory breakdown**: {bd_str}",
            f"- **Root NVMe available space**: `{avail} GiB` (all benchmark datasets & shared outputs stay on 5.2 TB NAS `/media/f`)",
            "- **Active GPUs**:",
        ])
        for g in live_5090.get("gpus", []):
            lines.append(f"  - GPU `{g}`")
        if live_5090.get("gpu0_tail"):
            lines.append(f"- **GPU 0 latest log**: `{live_5090['gpu0_tail'][-1]}`")
        if live_5090.get("gpu1_tail"):
            lines.append(f"- **GPU 1 latest log**: `{live_5090['gpu1_tail'][-1]}`")
    else:
        lines.append(f"- Live SSH check skipped/unavailable (`{live_5090.get('error', 'not probed')}`); hard cap enforced in `scripts/run_5090_job_queue.sh` (`MAX_LOCAL_GB=95`).")

    resume_note = f" (scheduled resume: `{tier2['resume_at_local']}`)" if tier2.get("resume_at_local") else ""
    lines.extend([
        "",
        "## 3. Tier-2 v2 Paired Training Status (`zbf-3090`, `tier2_paired_20261201`)",
        "",
        f"- **State**: `{tier2['state']}`{resume_note} | **Current Stage**: `{tier2['stage']}`",
        f"- **Stereo4D Cache Progress**: `{tier2['stereo4d_cache_progress']}` (Total cached `.npz`: train=`{tier2['full_cache_train_npz']}`, val=`{tier2['full_cache_val_npz']}`)",
        f"- **Completed Stages ({len(tier2['completed_stages'])})**: "
        + (", ".join(f"`{s}`" for s in tier2["completed_stages"]) if tier2["completed_stages"] else "none"),
    ])
    if tier2.get("selection"):
        lines.append(f"- **Validation Selection**: `{tier2['selection'].get('arm')}` — {tier2['selection'].get('reason', '')}")
    if tier2.get("heldout_selected_arm"):
        lines.append(f"- **Held-out PointOdyssey Test**: selected=`{tier2['heldout_selected_arm']}`, reused_teacher=`{tier2['heldout_reused_teacher']}`, paired_deltas=`{tier2['heldout_paired_means']}`")
    if tier2.get("pstudio_transfer_status"):
        lines.append(f"- **PStudio 6-clip Transfer**: `{tier2['pstudio_transfer_status']}`")

    lines.extend([
        "",
        "## 4. Completed `weidian-5090` Evaluations (Synced via 16T NAS)",
        "",
    ])
    rows_5090 = [(gpu, item) for gpu in ("gpu0", "gpu1") for item in res_5090.get(gpu, [])]
    if rows_5090:
        lines.extend([
            "| Worker | Dataset | Run | Seqs | ATE ↓ | AbsRel ↓ | AJ ↑ | APD ↑ | OA ↑ | Official Post-Q AJ ↑ | Max VRAM (GiB) |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for gpu, item in rows_5090:
            m = item["metrics"]
            def fmt(k: str, pct: bool = False) -> str:
                if k not in m:
                    return "—"
                return f"{m[k] * 100:.2f}%" if pct else f"{m[k]:.4f}"
            lines.append(
                f"| `{gpu}` | `{item['dataset']}` | `{item['run_name']}` | {item['num_sequences']} | "
                f"{fmt('ate_rmse')} | {fmt('abs_rel')} | {fmt('aj_3d', True)} | {fmt('apd_3d', True)} | "
                f"{fmt('oa', True)} | {fmt('official_post_query_aj_3d', True)} | {fmt('max_peak_vram_gib')} |"
            )
    else:
        lines.append("_No datasets completed yet on `weidian-5090`; GPU 0 (`row5g`) & GPU 1 (`row5g_focal_surface`) are actively running `tapvid3d_pstudio (156)`._")

    lines.extend([
        "",
        "## 5. RTX 3090 Post-Tier2 Light-Compute Queue (`~12–15 min` total)",
        "",
        f"- **Completed**: {len(light_3090['completed'])} / {len(LIGHT_3090_TARGETS)}",
        "- **Pending**: " + (", ".join(f"`{x}`" for x in light_3090["pending"]) if light_3090["pending"] else "none"),
        "",
        "Full machine-readable snapshots: "
        "[weidian_5090_20261202/summary.json](results/weidian_5090_20261202/summary.json) · "
        "[tier2_paired_20261201/status_snapshot.json](results/tier2_paired_20261201/status_snapshot.json)",
        "",
    ])
    return "\n".join(lines)


def _git_push_snapshots(commit_msg: str) -> bool:
    env = os.environ.copy()
    for k in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env.pop(k, None)

    paths = [
        str(SCHEDULE_MD.relative_to(ROOT)),
        str(SNAP_5090.relative_to(ROOT)),
        str(SNAP_TIER2.relative_to(ROOT)),
    ]
    pre_staged = subprocess.run(
        ["git", "diff", "--cached", "--name-only"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    unrelated = [p for p in pre_staged.stdout.splitlines() if p.strip() and p.strip() not in paths]
    if unrelated:
        print(f"[sync] Unrelated staged files detected ({unrelated}); skipping auto-commit.", flush=True)
        return False

    subprocess.run(["git", "add", *paths], cwd=ROOT, env=env, check=True)
    diff = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT, env=env, check=False)
    if diff.returncode == 0:
        print("[sync] No staged snapshot changes; skipping commit.", flush=True)
        return True
    subprocess.run(["git", "commit", "-m", commit_msg], cwd=ROOT, env=env, check=True)
    subprocess.run(["git", "fetch", "origin"], cwd=ROOT, env=env, check=True)
    subprocess.run(["git", "pull", "--rebase", "--autostash", "origin", "main"], cwd=ROOT, env=env, check=True)
    subprocess.run(["git", "push", "origin", "main"], cwd=ROOT, env=env, check=True)
    print(f"[sync] Pushed to origin/main: {commit_msg}", flush=True)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync multi-server training & eval progress to GitHub")
    parser.add_argument("--check-remote", action="store_true", help="Probe weidian-5090 via SSH for live GPU & disk audit")
    parser.add_argument("--push", action="store_true", help="Commit and push snapshots to origin/main")
    parser.add_argument("--force", action="store_true", help="Push even if milestone fingerprint is unchanged")
    args = parser.parse_args()

    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_FILE, "w", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        tier2 = collect_tier2_status()
        res_5090 = collect_5090_completed()
        live_5090 = probe_5090_live() if args.check_remote else {"reachable": False, "error": "not probed"}
        light_3090 = collect_3090_light_status()

        fp, label = build_milestone_fingerprint(tier2, res_5090, light_3090)
        prev = _read_json(MILESTONE_STATE) or {}
        changed = (prev.get("fingerprint") != fp) or bool(args.force)

        disk_note = ""
        if live_5090.get("reachable"):
            used_gb = live_5090["project_local_nvme_gib"]
            status_tag = "PASS" if live_5090.get("within_100gib_budget") else "EXCEEDED"
            disk_note = f", 5090_nvme={used_gb:.2f}/100GiB({status_tag})"

        if args.push and not changed:
            print(f"[sync] Milestone unchanged ({label}{disk_note}); keeping worktree clean.", flush=True)
            return

        SNAP_5090.parent.mkdir(parents=True, exist_ok=True)
        SNAP_TIER2.parent.mkdir(parents=True, exist_ok=True)
        SNAP_5090.write_text(
            json.dumps(
                {"updated_utc": now_utc, "live_5090": live_5090, "completed": res_5090},
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        SNAP_TIER2.write_text(
            json.dumps(
                {"updated_utc": now_utc, "tier2_paired_20261201": tier2, "light_3090": light_3090},
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        SCHEDULE_MD.write_text(
            render_schedule_markdown(now_utc, tier2, res_5090, live_5090, light_3090),
            encoding="utf-8",
        )

        if args.push:
            pushed = _git_push_snapshots(f"Sync multi-server progress ({label})")
            if pushed:
                MILESTONE_STATE.write_text(
                    json.dumps({"fingerprint": fp, "label": label, "updated_utc": now_utc}, indent=2) + "\n",
                    encoding="utf-8",
                )
        else:
            print(f"[sync] Updated local snapshots ({label}{disk_note}, changed={changed}).", flush=True)


if __name__ == "__main__":
    main()
