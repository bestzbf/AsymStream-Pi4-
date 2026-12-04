"""Export completed benchmark receipts from the approved B200 workspace."""

import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys

WORKSPACE = Path("/workspace/AsymStream-Pi4")
OXFORD = WORKSPACE / "outputs_external/oxford_spires_20261202"
B2 = WORKSPACE / "outputs_external/vggt_long_b2"
PREFIX = "experiments_benchmark/results"
OXFORD_DEST = f"{PREFIX}/oxford_spires_b200_20261202/b1"
B2_DEST = f"{PREFIX}/vggt_long_b2"
SCORER = "6d38be3d17a5ed926d6e1f9edc2eb23e9e7d94cf"
ADAPTERS = {
    "6a135bc7aa0bdf57a5f6f58ae244884869bf098506e16d402b0efdd9091b7a10",
    "a6b78109ca63a9f7dfed78646cd0fef10bf1577b734a93519feae0e8467c3c7e",
}
VGGT_LONG = "52711e462568f7d6410bf21400977869d6629226"
VGGT_WEIGHTS = {
    "model.pt": "d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0",
    "dino_salad.ckpt": "6b3f1720954293e83da6966c5cfcfc6713200d7fefadcca76fc51aeb80b3cada",
    "dinov2_vitb14_pretrain.pth": "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73",
}
B2_MATCHED = {
    "tum_long": ("tum_long", 2, "5a9328a648e58c194dd465e5afac2f982c226215555c8687e9c9dc3cb0bd186c"),
    "tum_dynamics": ("tum_dynamics", 4, "f89984c548bd7a0699fe104a2a38f6641845e3002365b2c607c5db4a83eaf3c0"),
    "bonn": ("bonn", 8, "ad8f806304ce5ef73365b7f2094cd5adcf3639330576232f316c7c432b80f3be"),
    "pointodyssey_test": ("pointodyssey", 13, "a46ed72ac9170379ab9a02b8bf9e79cdc842ef7393dca521fcb0faf82f49d15a"),
}
B2_OXFORD = {
    "pose": "33d602d3c1b66fd349d49b986b0e9b38d71af5ef0ddf13c8ac88a146c34f86e0",
    "dense": "50b74f6b1b9a466842e2f6155903aa08a6e7013aad1890756b00b7652d348d92",
}
EXTERNAL = ("lingbot-map-v2-causal", "stable3r-bounded")
METRICS = {"pose": ("ate_m", "rpe_translation_m", "rpe_rotation_deg"), "dense": ("cd_m", "f1_pct")}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def public(value):
    if isinstance(value, dict):
        return {key: public(item) for key, item in value.items()
                if key not in {"gpu_uuid", "error", "url", "token", "authorization", "password"}}
    if isinstance(value, list):
        return [public(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, str) and (value.startswith(("/", "file://", "~/")) or re.search(
            r"(?i)://[^/\s]+:[^/\s]+@|\b(?:gh[pousr]_|github_pat_)[a-z0-9_]+", value)):
        return None
    return value


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def validate_oxford(row, kind, method, scene, raw_count):
    plan_path = OXFORD / "plans/routes" / kind / scene / "plan/plan.json"
    plan = read(plan_path)
    frame = plan["scenes"][0]
    stride = 10 if kind == "dense" else 1
    frame_count = (raw_count + stride - 1) // stride
    expected = {
        "method": method, "scene": scene, "frame_count": frame_count, "plan_id": plan["plan_id"],
        "official_scorer_revision": SCORER, "protocol": plan["protocol"]["name"],
        "raw_ids_sha256": sha(json.dumps(frame["raw_ids"]).encode()),
        "input_sha256": sha(json.dumps(frame["image_sha256"]).encode()),
    }
    require(not plan["diagnostic"] and frame["name"] == scene and frame["raw_count"] == raw_count
            and len(frame["raw_ids"]) == frame_count,
            "unexpected Oxford plan")
    require(all(row.get(key) == value for key, value in expected.items()), "Oxford receipt identity differs")
    require(row.get("adapter_sha256") in ADAPTERS, "unexpected Oxford inference adapter")
    require(finite(row.get("vram_peak_reserved_gib")), "missing CUDA measurement")
    if row["status"] == "scored":
        require(all(finite(row.get("metrics", {}).get(key)) for key in METRICS[kind]), "missing score")
    else:
        require(row["status"] == "cuda_oom" and row.get("gpu_memory_before_mib", 1024) < 1024,
                "non-exclusive OOM or unfinished Oxford receipt")
    return plan


def collect_b1(output, counts):
    status = read(OXFORD / "b1/status.json")
    coverage = {}
    for kind, keys in METRICS.items():
        protocol = {"pose": "oxford_trajectory", "dense": "oxford_dense"}[kind]
        for method in (*EXTERNAL, "pi4-joint"):
            rows = []
            scenes = list(counts[protocol]) if method != "pi4-joint" else ["christ-church-05"]
            for scene in scenes:
                label = f"{kind}/{method}/{scene}"
                state = status["cases"].get(label, {})
                if state.get("state") not in {"scored", "cuda_oom"}:
                    continue
                try:
                    path = Path(state["receipt"])
                    allowed = {OXFORD / "b1/cases" / label / "result.json",
                               OXFORD / "cases" / f"{kind}_prefill" / method / scene / "result.json"}
                    require(path in allowed, "unexpected receipt path")
                    raw = path.read_bytes()
                    digest = sha(raw)
                    require(state.get("receipt_sha256", digest) == digest, "receipt hash differs")
                    row = json.loads(raw)
                    require(row["status"] == state["state"], "receipt status differs")
                    validate_oxford(row, kind, method, scene, counts[protocol][scene])
                    output[f"{OXFORD_DEST}/{label}.json"] = public(dict(row, receipt_sha256=digest))
                    rows.append(row)
                except (OSError, KeyError, TypeError, ValueError) as error:
                    print(f"B1 {label}: {error}", file=sys.stderr)
            scored = [row for row in rows if row["status"] == "scored"]
            coverage[f"{kind}/{method}"] = dict(
                scored=len(scored), cuda_oom=len(rows)-len(scored), expected=len(scenes))
            if method in EXTERNAL and len(scored) == len(scenes):
                coverage[f"{kind}/{method}"]["sequence_mean"] = {
                    key: statistics.mean(row["metrics"][key] for row in scored) for key in keys}
    output[f"{OXFORD_DEST}/coverage.json"] = coverage

    final_marker = OXFORD / "b1/aggregate_status.json"
    if not final_marker.is_file():
        return
    final = read(final_marker)
    if final.get("phase") != "complete" or final.get("incomplete") != []:
        return
    raw = (OXFORD / "b1/report.json").read_bytes()
    require(sha(raw) == final["report_sha256"], "B1 aggregate receipt SHA differs")
    report = json.loads(raw)
    require(report["official_scorer_revision"] == SCORER, "unexpected aggregate scorer")
    for kind in METRICS:
        for method in EXTERNAL:
            data = report["protocols"][kind]["methods"][method]["aggregate"]
            require(data.get("complete") and data.get("evaluated_scenes") == 10, "B1 aggregate is incomplete")
    output[f"{OXFORD_DEST}/report.json"] = public(dict(report, receipt_sha256=sha(raw)))


def validate_vggt_model(model):
    require(model.get("revision") == VGGT_LONG and model.get("method") == "vggt-long"
            and model.get("weights_sha256") == VGGT_WEIGHTS, "unexpected VGGT-Long model")


def collect_b2(output, counts):
    status_path = OXFORD / "b2/status.json"
    if not status_path.is_file():
        return
    for name, entry in read(status_path).get("cases", {}).items():
        if entry.get("state") not in {"scored", "cuda_oom", "existing", "complete", "complete_with_oom"}:
            continue
        try:
            folder = B2 / name
            matched = name in B2_MATCHED
            if not matched and name not in {f"oxford_christ-church-05_{kind}" for kind in METRICS}:
                continue
            path = folder / ("results.json" if matched else "result.json")
            require(Path(entry["receipt"]) == path, "unexpected B2 receipt path")
            raw = path.read_bytes()
            require(entry.get("receipt_sha256", sha(raw)) == sha(raw), "B2 receipt hash differs")
            row = json.loads(raw)
            require(row.get("method") == "vggt-long", "unexpected B2 method")
            if matched:
                dataset, count, digest = B2_MATCHED[name]
                plan = read(folder / "plan.json")
                expected = {"dataset": dataset, "split": "test", "manifest_sha256": digest}
                require(all(row.get(k) == plan.get(k) == v for k, v in expected.items()), "B2 manifest differs")
                model = read(folder / "vggt_long_model.json")
                validate_vggt_model(model)
                scope = row["source_scope"]
                seq = row["per_sequence"]
                names = [f"test/{item}" for item in scope["sequences"]] if name == "pointodyssey_test" else scope["sequences"]
                require(row["num_sequences"] == len(seq) == len(scope["sequences"]) == count
                        and len(set(scope["sequences"])) == count
                        and [item["seq"] for item in seq] == names,
                        "partial or mismatched B2 coverage")
                scored = [item for item in seq if item.get("oom") is False]
                require(row["num_scored"] == len(scored) and row["num_oom"] == count-len(scored)
                        and all(type(item.get("oom")) is bool for item in seq)
                        and (not scored or bool(row["means"])) and all(finite(v) for v in row["means"].values()),
                        "invalid B2 result")
                row["model"] = model
                row["status"] = "scored" if len(scored) == count else "complete_with_oom"
            else:
                kind = name.rsplit("_", 1)[1]
                scene = "christ-church-05"
                protocol = {"pose": "oxford_trajectory", "dense": "oxford_dense"}[kind]
                plan = validate_oxford(row, kind, "vggt-long", scene, counts[protocol][scene])
                require(plan["plan_id"] == B2_OXFORD[kind], "unexpected B2 Oxford plan")
                if row["status"] == "scored":
                    validate_vggt_model(row["model"])
            if finite(entry.get("peak_device_gib")):
                row["device_vram_peak_gib_sampled"] = entry["peak_device_gib"]
            output[f"{B2_DEST}/{name}.json"] = public(dict(row, receipt_sha256=sha(raw)))
        except (OSError, KeyError, TypeError, ValueError) as error:
            print(f"B2 {name}: {error}", file=sys.stderr)


def collect_pstudio_minival(output):
    folder = WORKSPACE / "outputs_external/pstudio_minival_external_20261204"
    receipt = folder / "runs/omega-spatialtrackerv2/results.json"
    if not receipt.is_file():
        return
    raw_plan = (folder / "manifest.json").read_bytes()
    digest = sha(raw_plan)
    require(digest == "80adbdf28940fd5e06950160c0ae5f1cf70a2af29b083d463404594714f37176",
            "PStudio official minival manifest changed")
    plan = json.loads(raw_plan)
    raw = receipt.read_bytes()
    row = json.loads(raw)
    scenes = row["per_sequence"]
    keys = ("official_aj_3d", "official_apd_3d", "official_oa")
    require(row.get("schema") == "asymstream-matched-baseline-v1"
            and row.get("dataset") == "tapvid3d_pstudio_minival"
            and row.get("method") == "omega-spatialtrackerv2"
            and row.get("num_sequences") == len(scenes) == 50
            and [scene.get("seq") for scene in scenes] == plan["sequences"]
            and row.get("total_frames") == 7500, "PStudio result does not cover the official full-length 50")
    require(all(scene.get("T") == 150
                and all(finite(scene.get(key)) for key in keys)
                and (receipt.parent / f"{i:04d}.npz").is_file()
                for i, scene in enumerate(scenes)), "PStudio scoring or archived predictions incomplete")
    require(all(math.isclose(row["means"][key], statistics.mean(scene[key] for scene in scenes),
                             rel_tol=1e-10, abs_tol=1e-12) for key in keys),
            "PStudio official aggregate differs from scene means")
    output[f"{PREFIX}/pstudio_minival_external_20261204/omega-spatialtrackerv2_runai.json"] = public(
        dict(row, receipt_sha256=sha(raw), canonical_manifest_sha256=digest))


def main():
    counts = read(OXFORD / "lingbot-official/benchmark/configs/frame_counts.json")
    output = {}
    if (OXFORD / "b1/status.json").is_file():
        collect_b1(output, counts)
    collect_b2(output, counts)
    try:
        collect_pstudio_minival(output)
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(f"PStudio: {error}", file=sys.stderr)
    print(json.dumps(output, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
