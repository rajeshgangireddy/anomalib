# Issue #3980: MPS memory growth and file-descriptor follow-up

## Reporter summary

[Issue #3980](https://github.com/open-edge-platform/anomalib/issues/3980) reports process memory growing from roughly 10 GB to 60 GB over 20 training epochs on an M1/MPS setup. The reporter's follow-up says clearing the MPS cache kept process memory below 12 GB for 40 epochs; live tensor allocation stayed stable while driver allocation fell after clearing. This suggests allocator caching may contribute, but does not establish the root cause ([follow-up](https://github.com/open-edge-platform/anomalib/issues/3980#issuecomment-7340879779)).

The reported run uses 368 custom images, batch size 16, four workers, 448x448 crops, Dinomaly in float32, and 5,000 steps. A local fit check with Anomalib 2.6.0 and Lightning 2.6.6 confirmed that `max_epochs=-11` raises `MisconfigurationException` before training; `-1` disables the epoch limit ([Lightning 2.6.1 source](https://github.com/Lightning-AI/pytorch-lightning/blob/2.6.1/src/lightning/pytorch/loops/fit_loop.py#L81-L98)). The reporter subsequently confirmed `-11` was a typo and corrected it to `-1`, so the typo cannot explain a successful multi-epoch run. A separate CUDA measurement also reported cached-memory reduction, but lacked a matched no-clear baseline ([comment](https://github.com/open-edge-platform/anomalib/issues/3980#issuecomment-7466862207)). The MPS follow-up also mentions “Too many open files”; its relationship to memory growth is unknown.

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

### 448px batch scaling after closing apps

After nonessential apps were closed and free system memory was rechecked, the reported base encoder was run for one training step at 448px, first with batch size 1 and then batch size 2. Both used synthetic data, zero workers, float32, and no cache clearing.

| Batch | Start/minimum free memory | Live allocation | Driver allocation | Process footprint | Outcome |
| --- | --- | --- | --- | --- | --- |
| 1 | 69% / 59% | 1.75 GiB | 2.00 GiB | 2.52 GiB | One step completed; no watchdog stop. |
| 2 | 71% / 52% | 2.19 GiB | 2.88 GiB | 3.40 GiB | One step completed; free memory recovered to 71% after exit. |

The batch-2 run used 19 percentage points of the 20-point free-memory-drop budget, so we stopped scaling synthetic runs rather than risk a larger run. A separate exact-settings batch-16/four-worker attempt is described below. No matched cache-clearing/no-clearing comparison was completed with the same encoder and settings. The reported MPS memory behavior is therefore still inconclusive: it was neither reproduced nor ruled out.

### Reported 448px/batch-16 configuration attempts

To match the posted setup as closely as possible, a fresh process used Anomalib `lib/v2.6.0` (commit `3759687e`), `vit_base_patch14_reg4_dinov2`, decoder depth 8, `target_layers=None`, 448x448 preprocessing, batch size 16, four workers, float32, seed 1234, a 10% train-derived validation split, `max_steps=5000`, `max_epochs=-1`, and no cache clearing. The remaining Dinomaly constructor defaults matched the reported values. Because the reporter's 368 private tiles were unavailable, input data was a deterministic 368-image subset of local MVTecAD Hazelnut `train/good` images (332 training, 36 validation samples). The harness logged the effective Trainer settings before fitting: MPS accelerator, 32-bit precision, `max_steps=5000`, and `max_epochs=-1`.

- Baseline system free memory was 70%; at fit start, live MPS allocation was 0.55 GiB and driver allocation was 0.57 GiB.
- During startup/first-batch processing, process-tree RSS peaked at 3.76 GiB and root process physical footprint reached 4.77 GiB. At the next watchdog sample, about 16 seconds after launch, free memory was 44% (a 26-point drop). The watchdog stopped the process on its configured 20-point drop limit, while free memory remained above the 35% floor.
- The run stopped before a training step completed (`global_step=0`); there is no post-step MPS allocator measurement and no multi-epoch growth result. After exit, system free memory recovered to 77%.

The watchdog sampled every second, but each system-memory check took about 1.2 seconds, so it observed a 26-point drop before it could terminate the process. This was an attempted exact configuration, not a completed 5,000-step reproduction. The local environment also differs from the reporter's Python 3.14.7/macOS 27.2.1: this attempt used Python 3.11.15/macOS 15.8.2, with PyTorch 2.13.0 and Lightning 2.6.5.

#### Unguarded rerun

The same configuration was rerun without the external watchdog; default macOS and PyTorch MPS safeguards were left unchanged. System free memory was 56% at launch. One training step completed, recording 1.66 GiB live MPS allocation, 11.59 GiB driver allocation (above the 10.67 GiB recommended maximum), and 12.22 GiB process physical footprint. The Metal command queue reported `Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory)`. The process then stalled without further step telemetry and was terminated; no epoch completed.

System free memory later reached 18%, with 9,747 MB of swap in use. About 30 seconds after the process exited, free memory recovered to 76% and reported swap use fell to 6,118 MB. This rerun began with less free memory than the guarded attempt (56% vs. 70%). The result shows an MPS allocation failure under this local condition, but does not measure multi-epoch memory growth. The local Python 3.11.15/macOS 15.8.2 also differs from the reporter's Python 3.14.7/macOS 27.2.1.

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

- The reported large MPS memory growth remains unconfirmed. The unguarded full batch-16 configuration completed one step, then hit an MPS out-of-memory error and stalled before completing an epoch; it does not establish whether memory grows over epochs. Do not infer CUDA behavior from these MPS measurements.
- The FD count increase is reproducible with four-worker loading, but the actual “Too many open files” exception was not reproduced. The raw PyTorch control makes an Anomalib-only fix unjustified without more evidence.
- `num_workers=0` is a useful diagnostic control. Persistent workers stabilized counts in a raw PyTorch test, but the current Folder datamodule does not expose a persistent-worker option; this is not a verified production workaround.
- To compare against the reporter's environment, request the complete redacted FD-error traceback, `ulimit -n`, `num_workers` and `persistent_workers` settings, per-epoch FD counts, actual `max_epochs`, and exact Lightning/PyTorch versions.
- The M1 watchdog scripts and raw logs were kept in the investigation session and are not included in this note. Only findings are committed here; no production fix is proposed.

## CUDA findings

### Environment and configuration

The CUDA runs used two NVIDIA GeForce RTX 3090 GPUs, driver 580.196.07, and CUDA 13.0. Both
environments used Python 3.11.14, PyTorch 2.13.0+cu130, and Lightning 2.6.6. The first used the
Anomalib 2.6.0 PyPI release; the second used `origin/main` at `ce2a69b308c9733eb3ff82b833eea8900c348334`
(package version `2.9.2.dev0`). The PyTorch and Lightning versions were held equal to match the
reporter's CUDA environment. Python differs from the reporter's Python 3.14.7.

The reporter's 368-image dataset was unavailable. The runs used the existing MVTecAD Hazelnut
`train/good` directory (391 real normal images) as a close-sized substitute, with the reported
Folder split settings, batch size 16, four workers, and seed 1234. Dinomaly used
`vit_base_patch14_reg4_dinov2`, 448x448 preprocessing, decoder depth 8, float32, and the reported
remaining constructor arguments. Each run used `max_steps=5000`, `max_epochs=-1`, and one GPU.
This yielded 5,000 steps over 228 epochs, with the last epoch partial. The validation split
contained only normal images.

Four runs compared Anomalib version and the reporter's CUDA cache-clearing callback:

| Run | Process RSS | End-of-epoch allocated | Reserved before/after cache clear | Open FDs |
| --- | --- | --- | --- | --- |
| 2.6.0, no callback | 1,826-1,874 MiB | 1,297 MiB through epoch 226; 1,533 MiB at stop | 11,694 MiB throughout | 82 through epoch 226; 86 at stop |
| 2.6.0, with callback | 1,826-1,874 MiB | 1,297 MiB through epoch 226; 1,532 MiB at stop | 11,656-11,808 / 1,662-1,666 MiB; 2,014 MiB after clear at stop | 82 through epoch 226; 86 at stop |
| `main`, no callback | 1,822-1,854 MiB | 1,297 MiB through epoch 226; 1,533 MiB at stop | 11,694 MiB throughout | 82 through epoch 226; 86 at stop |
| `main`, with callback | 1,822-1,872 MiB | 1,297 MiB through epoch 226; 1,532 MiB at stop | 11,656-11,808 / 1,662-1,666 MiB; 2,014 MiB after clear at stop | 82 through epoch 226; 86 at stop |

Across all runs, peak CUDA allocation was about 11,029-11,030 MiB and did not rise over time.
Process RSS stayed between roughly 1.78 and 1.83 GiB. Without the callback, CUDA reserved memory
remained constant at 11,694 MiB for all 5,000 steps. With the callback, reserved memory fell to
about 1.62 GiB after ordinary epochs while allocated memory stayed about 1.27 GiB. The terminal
partial epoch raised allocated memory to about 1.50 GiB and reserved memory after clearing to about
1.97 GiB, consistent across both Anomalib versions and similar to the reporter's posted CUDA
epoch-30 reading.

The open-FD count stayed at 82 at every full epoch boundary in all four runs; it was 86 only at the
final partial epoch. Eight DataLoader child processes were observed at epoch boundaries. No
monotonic FD increase, "Too many open files" error, or CUDA OOM occurred; the shell descriptor
limit was 1,048,576.

### Interpretation

- The reported per-epoch memory growth was **not reproduced on CUDA** with either Anomalib 2.6.0 or
  current `main`, even over the full 5,000-step training run.
- The difference between roughly 1.27 GiB allocated and 11.42 GiB reserved without cache clearing
  is allocator reservation, not evidence of live tensors accumulating. Clearing the cache reduced
  reserved memory without changing ordinary end-of-epoch allocated memory.
- Current `main` did not show a CUDA memory improvement over 2.6.0. The relevant Dinomaly source
  diff changes checkpoint compatibility but leaves the training step and model computation
  unchanged. These results therefore do not establish that a code fix landed on `main`.
- The Linux/CUDA training run did not reproduce the M1 CPU-only probe's per-epoch FD growth. The
  initial MPS report remains inconclusive: these CUDA results cannot rule out an MPS-specific
  behavior, and the exact 368-image dataset and Python 3.14 environment were unavailable.
- A search of upstream PRs for `3980` and Dinomaly memory-leak fixes found no existing fix PR. No
  draft fix PR was opened because no genuine CUDA memory leak was confirmed.

The harness and per-epoch CSVs were retained in the investigation session and are not committed.
