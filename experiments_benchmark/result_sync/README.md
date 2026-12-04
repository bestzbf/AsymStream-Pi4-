# Publishing completed benchmark results

The publisher reads finalized benchmark receipts over SSH. B200 Oxford B1, VGGT-Long B2 and PStudio verified external run receipts go into their benchmark directories. The 5090 evaluations retain their per-scene metrics, source receipt hashes, and available configuration and checkpoint fingerprints. Oxford tuning diagnostics on the 5090 are separate from the official B200 comparison.

A CUDA OOM in an exclusive memory boundary test is recorded as a terminal outcome. Coverage counts are available while Oxford runs finish. An Oxford mean is shown when the method has scores for the full ten-route scope. The final B1 report also requires the hash from the official aggregation step.

Run from the workstation with access to the two SSH aliases and the GitHub account.

```bash
git clone --bare https://github.com/bestzbf/AsymStream-Pi4-.git /path/to/publisher.git
python3 experiments_benchmark/result_sync/sync_completed_benchmarks.py --repo /path/to/publisher.git --dry-run
python3 experiments_benchmark/result_sync/sync_completed_benchmarks.py --repo /path/to/publisher.git
```

The publisher uses a separate bare clone and temporary Git index. It updates `origin/main` only when the validated result files change. When a host is unavailable, previously published results stay in Git and the other host can still publish. Completed runs from the current queues are checked every 10 minutes by the workstation's user LaunchAgent while the workstation is online.
