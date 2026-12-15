# Issue #3980: MPS memory growth and file-descriptor follow-up

## Reporter summary

[Issue #3980](https://github.com/open-edge-platform/anomalib/issues/3980) reports process memory growing from roughly 10 GB to 60 GB over 20 training epochs on an M1/MPS setup. The reporter's follow-up says clearing the MPS cache kept process memory below 12 GB for 40 epochs; live tensor allocation stayed stable while driver allocation fell after clearing. This suggests allocator caching may contribute, but does not establish the root cause ([follow-up](https://github.com/open-edge-platform/anomalib/issues/3980#issuecomment-7340879779)).

The reported run uses 368 custom images, batch size 16, four workers, 448x448 crops, Dinomaly in float32, and 5,000 steps. The posted `max_epochs=-11` is invalid for Lightning; `-1` disables the epoch limit ([Lightning 2.6.1 source](https://github.com/Lightning-AI/pytorch-lightning/blob/2.6.1/src/lightning/pytorch/loops/fit_loop.py#L81-L98)). A separate CUDA measurement also reported cached-memory reduction, but lacked a matched no-clear baseline ([comment](https://github.com/open-edge-platform/anomalib/issues/3980#issuecomment-7466862207)). The MPS follow-up also mentions “Too many open files”; its relationship to memory growth is unknown.

## M1 experiment environment and safeguards

Experiments ran against the local Anomalib checkout at commit `e5bd48cb`, with Python 3.11.15, PyTorch 2.13.0, Lightning 2.6.5, and macOS 15.8.2. PyTorch had an available MPS backend. The distribution metadata reported Anomalib `2.6.2.dev0`, while the checkout's `pyproject.toml` declared `2.9.2.dev0`.

The machine is an Apple M1 with 16 GiB unified memory. MPS `recommended_max_memory()` was 11,453,251,584 bytes (~10.67 GiB). Experiments used isolated process groups and a watchdog configured to stop at 12 GiB process-tree RSS, below 35% free system memory, a 20-percentage-point fall from the run's baseline, MPS driver allocation above 95% of the recommended maximum, loss of telemetry, or a run time limit. The MPS high-watermark safeguard was not disabled. A watchdog isolation self-test passed.

## MPS memory measurements

### Reduced synthetic run

A 20-epoch MPS run used the DINOv3 small encoder (`vit_small_patch16_dinov3.lvd1689m`), decoder depth 8, 112px inputs, batch size 16, zero workers, and synthetic Folder data. Cache clearing was disabled. The run completed 420 steps.

- After warm-up, live MPS allocation varied around 0.35–0.48 GiB (0.15–0.48 GiB including startup).
- Driver allocation reached ~1.75 GiB, then remained at ~1.87 GiB through the final epoch.
- Process RSS ended near 0.49 GiB; watchdog process footprint settled around 2.4 GiB after startup.
- System free memory dipped from 55% to roughly 39–41% and recovered after the run.

This is not the reported base DINOv2 encoder, input size, or batch size. It is a bounded control, not evidence that the reported configuration is safe.

### Base DINOv2 smoke

A one-step smoke test used the reported base encoder (`vit_base_patch14_reg4_dinov2`) at 112px and batch size 1, with synthetic data and no cache clearing. The step completed with ~1.73 GiB live allocation, ~1.91 GiB driver allocation, and ~2.56 GiB process physical footprint. System free memory fell from 62% to 42%; the watchdog stopped teardown at the selected 20-point drop, and memory subsequently recovered.

The reported 448px/batch-16 configuration was **not** attempted. No matched cache-clearing/no-clearing comparison was completed with the same encoder and settings. The reported MPS memory behavior is therefore inconclusive on this machine: it was neither reproduced nor ruled out.

## File-descriptor measurements

CPU-only Folder probes used the same `train_dataloader()` object across epochs, batch size 16, and a synthetic dataset with 332 training samples (21 batches per epoch). With four workers, parent FD counts were 9, 13, 17, …, 65 over 15 epochs—an increase of four per epoch. No multiprocessing children remained active at epoch boundaries. A spot `lsof` inspection showed the growing parent descriptors as Unix sockets.

| Probe | Parent FDs at epoch end | Result |
| --- | --- | --- |
| Folder, four workers, 15 epochs | 9, 13, 17, …, 65 | Increased by four per epoch. |
| Folder, zero workers, 15 epochs | 4 throughout | Flat. |
| PyTorch `TensorDataset` backed by a pre-existing tensor, four workers, 15 epochs | 6 throughout | Flat. |
| Plain PyTorch dataset creating a fresh tensor per sample, four workers | 9, 13, …, 61 through 14 completed epochs | Same increase; watchdog time limit stopped the run before epoch 15. |
| Plain PyTorch fresh-tensor dataset with `persistent_workers=True`, four workers, 15 epochs | 47 throughout | No per-epoch increase; workers stayed alive across epochs and exited when the probe ended. |

The normal Anomalib image datamodule constructs `DataLoader` without enabling persistent workers (`src/anomalib/data/datamodules/base/image.py`). The raw PyTorch fresh-tensor control also showed the FD trend, so this is not isolated to Anomalib's Folder datamodule. The results implicate worker restart/tensor IPC behavior but do not identify the upstream component or establish the reporter's exact failure. No “Too many open files” error occurred locally; the shell's descriptor limit was 1,048,575.

The fresh-tensor run was stopped at its time limit and emitted a `resource_tracker` warning about semaphore cleanup. This warning followed the bounded stop; it is not evidence that the completed Folder run left workers running.

## Interpretation and follow-up

- The reported large MPS memory growth remains unconfirmed. Do not infer CUDA behavior from these MPS measurements.
- The FD count increase is reproducible with four-worker loading, but the actual “Too many open files” exception was not reproduced. The raw PyTorch control makes an Anomalib-only fix unjustified without more evidence.
- `num_workers=0` is a useful diagnostic control. Persistent workers stabilized counts in a raw PyTorch test, but the current Folder datamodule does not expose a persistent-worker option; this is not a verified production workaround.
- To compare against the reporter's environment, request the complete redacted FD-error traceback, `ulimit -n`, `num_workers` and `persistent_workers` settings, per-epoch FD counts, actual `max_epochs`, and exact Lightning/PyTorch versions.
- The M1 watchdog scripts and raw logs were kept in the investigation session and are not included in this note. Only findings are committed here; no production fix is proposed.
