"""Read completed 5090 benchmark receipts and emit a portable publication mapping."""

import hashlib
import json
import math
from pathlib import Path
import re
import sys


SHARED = Path("/media/f/zbf/shared_results")
FAST_OUTPUTS = Path("/mnt/zbf/AsymStream-Pi4-fast/outputs")
COUNTS = {
    "bonn": 8,
    "pointodyssey": 13,
    "sintel": 21,
    "tum_dynamics": 4,
    "tum_long": 2,
    "tapvid3d_pstudio": 156,
    "tapvid3d_pstudio_minival": 50,
}
ROUTE_A = (
    "row5g_mkgauge", "row5g_no_asym_kv", "row5g_no_gcr",
    "row5g_focal_surface", "row5i_long_horizon_loop_pgo",
    "row5i_no_gcr_loop_pgo_only", "row5j_3d_covis_pcm_pgo",
)
ROUTE_B = ("row7a_latent_adapter_no_gcr", "row7b_latent_adapter_plus_row5i",
           "row7b_route_b_plus_row5k")
PSTUDIO = {
    "tapvid3d_pstudio": ("row5g_asymstream_pose_gcr", "row5g_focal_surface"),
    "tapvid3d_pstudio_minival": ("row5g_po_static_visibility", "row5g_target_surface"),
}
OXFORD = (
    "row5i_stitch_only", "row5i_no_gcr_loop_pgo_only", "row5i_long_horizon_loop_pgo",
    "row5j_3d_covis_pcm_pgo", "row5k_odom_rot_chain_pgo", *ROUTE_B,
)
SHA_KEYS = (
    "config_sha256", "latent_adapter_checkpoint_sha256", "weights_sha256",
    "input_sha256", "data_sha256", "gt_sha256", "raw_ids_sha256", "manifest_sha256",
)
METRIC_KEYS = frozenset("""
T abs_rel aj_3d aj_3d_reapp apd_3d apd_3d_reapp ate_rmse delta_125 delta_125_2
delta_125_3 delta_avg_2d depth_scale fps max_frames_succeeded max_peak_vram_gib
mean_fps mean_peak_vram_gib mte_2d mte_3d num_chunks num_long_occl_tracks oa
oa_reapp official_aj_3d official_apd_3d official_oa official_post_query_aj_3d
official_post_query_apd_3d official_post_query_oa oom oom_rate peak_vram_gib
rpe_rot_deg rpe_trans sim3_scale survival_2d survival_3d
""".split())
DIAG_KEYS = frozenset("""
num_loop_edges loop_edges_pcm_kept loop_candidates_tried loop_skipped_radius
gcr_triggers gcr_skipped_global_covis gcr_rejected_rpe_guard pg_init_cost pg_final_cost
""".split())
HEX64 = re.compile(r"[0-9a-f]{64}")
SAFE_SEGMENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")


def stable_json(path, folder):
    if not path.is_file() or not path.resolve().is_relative_to(folder.resolve()):
        return None
    with path.open("rb") as handle:
        data = handle.read(4_000_001)
    if len(data) > 4_000_000:
        raise ValueError("Receipt exceeds the expected size limit")
    return json.loads(data), hashlib.sha256(data).hexdigest()


def scalars(row, keys):
    return {
        key: value for key, value in row.items()
        if key in keys and type(value) in (int, float, bool) and math.isfinite(value)
    }


def fingerprints(row):
    return {
        k: row[k] for k in SHA_KEYS
        if isinstance(row.get(k), str) and HEX64.fullmatch(row[k])
    }


def metadata(origin, digest, kind):
    return {"host": "weidian-5090", "source_collection": origin,
            "source_receipt_sha256": digest, "benchmark_scope": kind}


def take_result(payload, origin, digest, dataset, method):
    run_name = f"{method}_{dataset}_test"
    summary, scenes = payload.get("summary"), payload.get("per_sequence")
    if payload.get("run_name") != run_name or not isinstance(summary, list) or len(summary) != 1:
        raise ValueError("Unexpected run name or summary")
    if not isinstance(scenes, dict) or len(scenes) != COUNTS[dataset]:
        raise ValueError("Incomplete scene coverage")
    row = summary[0]
    if (row.get("method"), row.get("dataset"), row.get("split")) != (method, dataset, "test"):
        raise ValueError("Result identity differs from its expected case")
    identity = fingerprints(row)
    if "config_sha256" not in identity:
        raise ValueError("Missing configuration fingerprint")
    if method in ROUTE_B and "latent_adapter_checkpoint_sha256" not in identity:
        raise ValueError("Missing trained adapter fingerprint")
    required = {
        "official_aj_3d", "official_apd_3d", "official_oa",
    } if dataset in PSTUDIO else {"ate_rmse", "rpe_trans", "abs_rel"}
    output = {}
    for scene, measured in sorted(scenes.items()):
        if not all(SAFE_SEGMENT.fullmatch(part) for part in scene.split("/")):
            raise ValueError("Invalid scene identifier")
        clean = scalars(measured, METRIC_KEYS)
        reported_frames = clean.get("T")
        if measured.get("seq") != scene or type(reported_frames) is not int or reported_frames <= 0:
            raise ValueError("Incomplete scene row")
        oom = clean.get("oom")
        if type(oom) is not bool or (not oom and not required <= clean.keys()):
            raise ValueError("Scene did not report a terminal outcome")
        output[scene] = {"seq": scene, **clean, **fingerprints(measured)}
    completed = sum(not row["oom"] for row in output.values())
    coverage = {"expected": COUNTS[dataset], "terminal": len(output),
                "scored": completed, "oom": len(output) - completed}
    if completed and not required <= scalars(row, METRIC_KEYS).keys():
        raise ValueError("Finished run is missing aggregate scores")
    kind = "archived_route_a_variant" if origin == "gpu1_archive_row5j_v1_1080" else "benchmark"
    return {
        "run_name": run_name, "publication": metadata(origin, digest, kind), "coverage": coverage,
        "summary": [{"method": method, "dataset": dataset, "split": "test",
                     **scalars(row, METRIC_KEYS), **identity}],
        "per_sequence": output,
    }


def take_oxford(payload, origin, digest, method):
    scores = scalars(payload["metrics"], {"valid_gt_frames", "ate_m", "sim3_scale",
        "rpe400_trans_m", "rpe400_rot_deg", "rpe800_trans_m", "rpe800_rot_deg"})
    if payload.get("num_frames") != 3961 or scores.get("valid_gt_frames") != 3961:
        raise ValueError("Oxford diagnostic does not cover the full route")
    if not {"ate_m", "rpe400_trans_m", "rpe800_trans_m"} <= scores.keys():
        raise ValueError("Oxford diagnostic has no complete pose metrics")
    identity = fingerprints(payload.get("provenance", {}))
    if "config_sha256" not in identity:
        raise ValueError("Missing Oxford configuration fingerprint")
    if method in ROUTE_B and "latent_adapter_checkpoint_sha256" not in identity:
        raise ValueError("Missing Oxford trained adapter fingerprint")
    return {
        "method": method, "scene": "christ-church-05",
        "publication": metadata(origin, digest, "local_oxford_diagnostic"),
        "provenance": identity,
        **scalars(payload, {"num_frames", "num_chunks", "peak_vram_gib", "inference_seconds"}),
        "metrics": scores, "pipeline_diag": scalars(payload.get("pipeline_diag", {}), DIAG_KEYS),
    }


def take_history(payload, origin, digest):
    if not isinstance(payload, list) or [row.get("epoch") for row in payload] != list(range(8)):
        raise ValueError("Route B history has not finished all eight planned epochs")
    keys = frozenset("""
epoch train_loss val_loss val_cross_scale val_cross_pose val_depth lr sec
""".split())
    history = [scalars(row, keys) for row in payload]
    if any(not {"epoch", "train_loss", "val_loss"} <= row.keys() for row in history):
        raise ValueError("Invalid Route B training history")
    return {"publication": metadata(origin, digest, "training_diagnostic"), "epochs": history}


def main():
    mapped = {}

    def add(dest, root, path, convert):
        try:
            source = stable_json(path, root)
            if source is not None:
                mapped[f"verified_5090/{dest}.json"] = convert(*source)
        except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
            print(f"Skipping {dest}: {type(exc).__name__}", file=sys.stderr)

    def add_eval(origin, root, dataset, method, folder):
        name = f"{method}_{dataset}_test_results.json"
        add(f"{origin}/{dataset}/{method}", root, folder / name,
            lambda payload, digest: take_result(payload, origin, digest, dataset, method))

    for origin, root in (("gpu0_nas", SHARED / "weidian-5090-gpu0"),
                         ("gpu1_nas", SHARED / "weidian-5090-gpu1"),
                         ("fast_outputs", FAST_OUTPUTS)):
        for dataset in COUNTS:
            methods = PSTUDIO.get(dataset, (*ROUTE_A, *ROUTE_B))
            for method in methods:
                add_eval(origin, root, dataset, method, root / dataset)
        for method in OXFORD:
            add(f"diagnostics/{origin}/oxford_cc05/{method}", root,
                root / "oxford_cc05" / f"{method}_cc05_results.json",
                lambda payload, digest: take_oxford(payload, origin, digest, method))
    archive = SHARED / "weidian-5090-gpu1/archive_row5j_v1_1080"
    for dataset in ("bonn", "tum_dynamics", "tum_long"):
        add_eval("gpu1_archive_row5j_v1_1080", archive, dataset, "row5j_3d_covis_pcm_pgo", archive)
    origin = "route_b_train_nas"
    root = SHARED / "route_b_latent_adapter_v1"
    add("diagnostics/route_b_training_history", root, root / "history.json",
        lambda payload, digest: take_history(payload, origin, digest))
    json.dump(mapped, sys.stdout, allow_nan=False, sort_keys=True, separators=(",", ":"))
    print()


if __name__ == "__main__":
    main()
