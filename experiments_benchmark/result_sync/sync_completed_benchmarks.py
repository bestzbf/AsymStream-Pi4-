"""Publish verified B200 and 5090 benchmark receipts to AsymStream-Pi4 main."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile

ORIGIN = "https://github.com/bestzbf/AsymStream-Pi4-.git"
RESULTS = "experiments_benchmark/results/"
B200_DIRECTORIES = (
    f"{RESULTS}oxford_spires_b200_20261202/b1/",
    f"{RESULTS}vggt_long_b2/",
    f"{RESULTS}pstudio_minival_external_20261204/",
)
TRACK_EVERYTHING_DEST = f"{RESULTS}pstudio_minival_external_20261204/trackeverything_rtx5090.json"
SSH_TARGETS = {
    "b200-work-ab29a95d": "collect_b200.py",
    "weidian-5090": "collect_5090.py",
}
HERE = Path(__file__).resolve().parent
SAFE_PATH = re.compile(r"(?:[A-Za-z0-9_][A-Za-z0-9_.-]*/)+[A-Za-z0-9_][A-Za-z0-9_.-]*\.json")


def collect(host, helper):
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
               "-o", "ServerAliveInterval=7", "-o", "ServerAliveCountMax=2", host, "python3 -"]
    proc = subprocess.run(command, input=(HERE / helper).read_bytes(),
                          capture_output=True, timeout=70, check=True)
    raw = json.loads(proc.stdout)
    prefixes = B200_DIRECTORIES if helper == "collect_b200.py" else (f"{RESULTS}verified_5090/",)
    records = {}
    for path, receipt in raw.items():
        if helper == "collect_5090.py" and not path.startswith(RESULTS):
            path = RESULTS + path
        allowed = path.startswith(prefixes) or (helper == "collect_5090.py" and path == TRACK_EVERYTHING_DEST)
        if not allowed or not SAFE_PATH.fullmatch(path) or not isinstance(receipt, dict):
            raise ValueError(f"Unexpected result path for {host}")
        records[path] = (json.dumps(receipt, indent=2, ensure_ascii=False, sort_keys=True,
                                    allow_nan=False) + "\n").encode()
    for line in proc.stderr.decode(errors="replace").splitlines():
        if line.startswith(("B1 ", "B2 ", "PStudio: ", "[5090] ", "Skipping PStudio TrackEverything: ")):
            print(line, file=sys.stderr)
    return records


def git(repo, *args, data=None, env=None, check=True):
    return subprocess.run(["git", "--git-dir", str(repo), *args], input=data,
                          capture_output=True, env=env, check=check, timeout=75)


def publish(repo, files, dry_run, setup):
    if git(repo, "remote", "get-url", "origin").stdout.decode().strip() != ORIGIN:
        raise ValueError("Unexpected Git remote")
    if setup:
        for name in (*SSH_TARGETS.values(), "sync_completed_benchmarks.py", "README.md"):
            files[f"experiments_benchmark/result_sync/{name}"] = (HERE / name).read_bytes()
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    for _ in range(3):
        git(repo, "fetch", "--quiet", "--no-tags", "origin", "refs/heads/main", env=env)
        base = git(repo, "rev-parse", "FETCH_HEAD").stdout.decode().strip()
        with tempfile.TemporaryDirectory(prefix="asymstream-result-git-") as folder:
            index_env = dict(env, GIT_INDEX_FILE=str(Path(folder) / "index"))
            git(repo, "read-tree", base, env=index_env)
            updates = []
            for path, payload in sorted(files.items()):
                if PurePosixPath(path).name == "coverage.json":
                    previous = git(repo, "show", f"{base}:{path}", check=False)
                    if previous.returncode == 0:
                        old, new = json.loads(previous.stdout), json.loads(payload)
                        if any(key not in new or old[key]["scored"] + old[key]["cuda_oom"]
                               > new[key]["scored"] + new[key]["cuda_oom"] for key in old):
                            continue
                blob = git(repo, "hash-object", "-w", "--stdin", data=payload).stdout.decode().strip()
                updates.append(f"100644 {blob}\t{path}\n")
            git(repo, "update-index", "--index-info", data="".join(updates).encode(), env=index_env)
            tree = git(repo, "write-tree", env=index_env).stdout.decode().strip()
            changes = git(repo, "diff-tree", "--no-commit-id", "--name-only", "-r", base, tree).stdout.splitlines()
            if not changes:
                print(f"No new benchmark receipts at {base}.", flush=True)
                return
            if dry_run:
                print(f"Ready to publish {len(changes)} files on {base}.", flush=True)
                return
            commit = git(repo, "commit-tree", tree, "-p", base, "-m",
                         "Publish verified benchmark results", env=env).stdout.decode().strip()
        push = git(repo, "push", "origin", f"{commit}:refs/heads/main", env=env, check=False)
        if push.returncode == 0:
            print(f"Published {len(changes)} files to origin/main at {commit}.", flush=True)
            return
        if b"non-fast-forward" not in push.stderr and b"fetch first" not in push.stderr:
            raise RuntimeError(push.stderr.decode(errors="replace")[-1500:])
    raise RuntimeError("origin/main changed during all three publish attempts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Dedicated bare publisher clone")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--include-setup", action="store_true", help="Publish the collector source and instructions")
    args = parser.parse_args()
    files = {}
    failed = False
    with ThreadPoolExecutor(max_workers=len(SSH_TARGETS)) as pool:
        jobs = {host: pool.submit(collect, host, helper) for host, helper in SSH_TARGETS.items()}
        for host, job in jobs.items():
            try:
                records = job.result()
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                print(f"{host}: collector failed ({type(error).__name__}); existing Git results kept", file=sys.stderr)
                failed = True
            else:
                print(f"{host}: {len(records)} verified records", flush=True)
                files.update(records)
    if files or args.include_setup:
        publish(args.repo, files, args.dry_run, args.include_setup)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
