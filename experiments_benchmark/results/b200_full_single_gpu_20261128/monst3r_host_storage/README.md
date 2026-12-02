# MonST3R host storage on B200

The TUM Dynamics compatibility run keeps the upstream bidirectional image pairs, pair batch size of four, SEA-RAFT batches of twelve, full sequences and 300 global alignment iterations. During the first 1,065-frame sequence, the native pair loop retained 46.4 GiB of anonymous host memory before the evaluation process was stopped. That attempt produced no scene score.

The overlay writes large CPU pair outputs directly into file-backed tensors in their original order. It also uses file-backed CPU stacks in the optimizer and materializes each batch of edge images when SEA-RAFT requests it. The CUDA operations, tensor precision, camera initialization and optimizer follow the frozen evaluator. Linux releases each temporary file when the last mapping closes. Set `MONST3R_HOST_SCRATCH` to a writable local disk with space for the full sequence.

## Numerical comparison

The real-input check used frames 0, 2, 4, 6 and 8 of `rgbd_dataset_freiburg3_walking_halfsphere`, at the benchmark input size of 384 × 512. Against the native path, the image-pair order, pair outputs, inputs to global optimization, final camera poses and final depths matched bit for bit. Both paths peaked at 4,833.1 MiB of CUDA allocation on the five frames. A separate CPU check covered a final partial batch, mixed image sizes, 24 parameter-stack variants and ten flow-indexing cases. [Real B200 comparison](real_b200_parity.json) · [CPU checks](host_storage_cpu_parity.json)

## Reproduction

Use the staged MonST3R assets for the matched benchmark, including its runtime dependencies. The staging script verifies the upstream source hashes, links the existing model weights and creates a separate asset tree. The examples use absolute paths to the original assets and the new directory.

```bash
python prepare_monst3r_host_assets.py "$ASSETS" "$SPOOLED_ASSETS"
CUDA_VISIBLE_DEVICES='' python test_monst3r_host_storage.py \
  "$ASSETS/sources/monst3r" "$SPOOLED_ASSETS/sources/monst3r" \
  --receipt cpu_parity.json
```

Use the new tree as the evaluator's `--asset-root`. The TUM compatibility run also uses the documented OpenCV SQPnP failed-fit handling. [Original MonST3R source](https://github.com/Junyi42/monst3r/tree/574cc77ad278bad582f470e5382624e01f8769a7) · [Matched benchmark revision](https://github.com/bestzbf/AsymStream-Pi4-/tree/970da4498722dede5b37f5087d6a0cfc42c5b9e0)

The four full TUM Dynamics videos contain 3,571 matched frames. The evaluator scored 0 of the four videos and recorded CUDA out-of-memory errors on 4. [Per-scene results and allocator measurements](formal_run.json) · [Frozen benchmark output](../monst3r_tum_sqpnp_retry.json)
