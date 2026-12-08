# UniCRS Baseline Provenance Log

> CAP-5 artifact: every deviation from the official 2022 pin-set recorded for defensibility.

## Reference

Wang et al., "UniCRS: Towards Unified Conversational Recommender Systems via Knowledge-Enhanced Prompt Learning", KDD 2022, arXiv:2206.09363

Official repo: https://github.com/RUCAIBox/UniCRS

## Environment

| Component | Official (2022) | Portable (self-run) | Notes |
|-----------|-----------------|---------------------|-------|
| OS | linux + CUDA 11.1 | Docker on Ubuntu 26.04 | Containerized |
| Python | 3.8.13 | 3.10 | Wheels unavailable for 3.8 |
| PyTorch | 1.8.1 + cu111 | 2.1.2 + cu121 | Driver 595.99.02 / CUDA 13.2 (dogbench-gpu, updated 2026-10-27 from 595.91.07) |
| transformers | 4.15.0 | 4.30.2 | API compatibility preserved |
| accelerate | 0.8.0 | 0.20.3 | Accelerate API updated |
| torch-geometric | 2.0.1 | 2.4.0 | PyG wheel index |
| torch-scatter | cu111 build | 2.1.2+pt21cu121 | PyG wheel index |
| torch-sparse | cu111 build | 0.6.18+pt21cu121 | PyG wheel index |

## Hardware

| Spec | Official | Self-run |
|------|----------|----------|
| GPU | 24 GB VRAM | dogbench-gpu: RTX 4060 8 GB VRAM (stages 5–8; laptop RTX 3050 4 GB ran stages 0–4) |
| Host kernel | - | Ubuntu 26.04, kernel 7.0.0-38-generic (story 1.6 reboot, 2026-10-27) |
| RAM | - | 30 GiB |
| Disk | - | 293 GiB free at story 1.3 |

## Batch Size Deviations (8 GB VRAM constraint; chosen by story 1.6 calibration, 2026-10-27)

| Stage | README batch | Self-run batch | grad_accum | Reason |
|-------|--------------|----------------|------------|--------|
| train_pre | 64 train, 128 eval | 16 train, 64 eval | 4 | 8 GB VRAM: 64×1 and 32×2 OOM on the first step; 16×4 real peak 7,377 MiB, absolute worst-case (full-length padding) 7,757 MiB fits |
| train_conv | 8 train, 16 eval | 8 train, 16 eval (= README) | 1 | 8×1 fits with margin (peak 6,449 MiB) and is 21% faster than 4×2; eval 32 OOMs (single 1.47 GiB block) |
| train_rec | 64 train, 64 eval | 16 train, 64 eval | 4 | same memory profile as train_pre (identical 200+200 padding caps) |
| infer_conv | 64 eval | 16 eval | - | 32 OOMs; 16 gives ~0.85 s/batch with the KV patch ≈ 1.1 h for all 70,586 samples |

Effective batches stay at README values (pre 64 / conv 8 / rec 64) via gradient accumulation; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (Dockerfile, patch 15) is required for these numbers. Prior 4 GB plan values (pre 16×4 / conv 2×4 / rec 16×4, eval 32) were never executed — the laptop ran stages 0–4 only.

## Code Patches

| File | Line | Old | New | Reason |
|------|------|-----|-----|--------|
| Dockerfile | 2 | `FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04 AS base-cuda` | `FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04@sha256:f4d8e1264366940438f0353da6f289c7bef069d993d111f8106086ccd18c4a30 AS base-cuda` | Story 1.3: 12.1.0 base is EOL; 12.1.1 pinned by digest for reproducible builds (torch cu121 wheels bundle their own CUDA/cuDNN) |
| Dockerfile | 12 | (absent) | `ENV WANDB_MODE=disabled` | Story 1.3: training scripts import wandb; runs must stay offline, never hit wandb servers |
| .dockerignore | new | (absent) | `data/`, `runs/`, `save/`, `hf_cache/`, `.git` | Story 1.3: build context must not bake datasets, outputs or git history into the image (AD-1: data is mounted, not copied) |
| Makefile | 13 | smoke imports torch, transformers, accelerate, torch_scatter | smoke imports torch, transformers, accelerate, torch_geometric, torch_scatter, torch_sparse, loguru, nltk, wandb, numpy, tqdm and prints versions + `cuda=True` | Story 1.3: smoke must cover every third-party module the training scripts use |
| requirements.lock | (whole file) | 23 top-level pins | full transitive freeze from the working container (+ loguru, nltk, wandb), `--extra-index-url` (cu121) and `--find-links` (pyg) kept, `+cu121` / `+pt21cu121` local versions kept | Story 1.3: locked, rebuildable environment |
| requirements-cpu.lock | (unchanged) | 23 top-level pins | kept minimal (not frozen) | Story 1.3 decision: CPU variant is unused for baseline stages; frozen only if a CPU run becomes load-bearing |
| Makefile | 36–52 (stage 5–7 targets) | commands run from `/app`; scripts live in `/app/src` | `cd src &&` before every `accelerate launch` | Story 1.5 (stack.md patch 1) |
| Makefile | 36–52 (stage 5–7 targets) | `-v $(DATA):/app/data` read-write, nothing staged — the code reads `src/data/<dataset>` relative to cwd | `-v $(DATA):/app/data:ro` plus the target copies its variant into the container's `src/data/redial/`; stage 5 then overwrites the three jsonl with `data/redial_pre/`'s | Story 1.5 (stack.md patch 2; variant directories created by story 1.4) |
| Makefile | 45, 51 (stage6-infer, stage7) | `-v $(SAVE):/app/save` | `-v $(SAVE):/app/src/save` — `infer_conv.py:163` writes `save/redial` relative to `/app/src` | Story 1.5 (stack.md patch 3) |
| Makefile | 51–52 (stage7) | `python data/redial_gen/merge.py --gen_file_prefix dialogpt` run from `/app` | `(cd data/redial_gen && python merge.py --gen_file_prefix unicrs-conv)`, then `mkdir -p save/redial_gen && cp data/redial_gen/*_data_processed.jsonl save/redial_gen/` | Story 1.5 (stack.md patch 4) + prefix change: `infer_conv.py:165` names outputs after `--prompt_encoder`'s parent folder, so stage 6 now writes `save/redial/unicrs-conv_{train,valid,test}.jsonl` and merge must consume that prefix |
| `src/data/redial_gen/merge.py` | 8 | `dataset = 'inspired'` | `dataset = 'redial'` | Story 1.5 (stack.md patch 5): upstream hard-codes the wrong dataset; merge would read `data/inspired/` and `save/inspired/` |
| `src/model_gpt2.py` | 585–588 | `def prepare_inputs_for_generation(self, input_ids, past=None, prompt_embeds=None, **kwargs)` — transformers 4.30.2 passes the cache as `past_key_values`, so `past` stayed empty, the KV cache was unused and generation ran ~10× slower | first line of the body: `past = kwargs.pop("past_key_values", past)` (the return dict already forwards `past_key_values`) | Story 1.5 (stack.md patch 6); **CONFIRMED by story 1.6 (2026-10-27)**: greedy outputs on the first 64 test dialogues byte-identical with and without the patch (both sha256 `3b53499e811e257508aacec2092018ded3b75f6d1910e80548031c748a0bc64b`, `runs/calib/kv-{on,off}/save/redial/`); generation ~8× faster with it (28 s → 3.3 s per 4 batches). Kept |
| Makefile | 36–52 (stage 5–7 targets) | `--prompt_encoder ../runs/unicrs-prompt-pre` (stage 6 infer: `../runs/unicrs-conv`) — `KGPrompt.load` (model_prompt.py:140) reads `<dir>/model.pt`, which exists only under `best/` and `final/` | `--prompt_encoder ../runs/unicrs-prompt-pre/best` (stage 6 infer: `../runs/unicrs-conv/best`, no trailing slash so outputs keep the `unicrs-conv_` prefix) | Story 1.5 (stack.md patch 10) |
| Makefile | 36–52 (stage 5–7 targets) | targets overwrite existing outputs; log starts with docker output | host-side guard aborts a target whose output already exists (`runs/unicrs-prompt-pre`, `runs/unicrs-conv`, `save/redial/unicrs-conv_*.jsonl`, `runs/unicrs-rec`, `save/redial_gen`); stage 7 also requires the stage 6 outputs to exist; every target echoes `git rev-parse HEAD` as the first log line | Story 1.5 (stack.md patch 12, Makefile part; output isolation AD-4, clean-checkout rule) |
| Makefile | 58–60 (`clean`) | `docker rmi` **plus** `rm -rf $(RUNS)/* $(SAVE)/*` | `docker rmi` only | Story 1.5 (stack.md patch 12): `make clean` must never delete outputs |
| Dockerfile | after `COPY . .` | (absent) | `RUN chmod -R a+rwX /app/src` | Story 1.6 (stack.md patch 13, decision D-1, owner approved 2026-10-27): stage targets run `--user $(id -u):$(id -g)`, so the container user needs write access to the baked tree for data staging (`src/data/redial`, `src/data/redial_gen`) and loguru sinks (`src/log`) |
| Makefile | all `docker run` lines (smoke, stage2–stage7) | containers run as root; every file they write into mounted host dirs is root-owned (the laptop's root-owned `hf_cache/` is prior evidence) | `UID_ARGS = --user $(id -u):$(id -g) -e HOME=/tmp` added to every `docker run` | Story 1.6 (stack.md patch 13, decision D-1): outputs under `runs/` and `save/` are owned by the invoking user on the shared server; verified by a uid-1000 dry-run (staging `cp`, `log/` creation, `data/redial_gen` mkdir) |
| `src/train_pre.py`, `src/train_conv.py`, `src/train_rec.py`, `src/infer_conv.py` | 76 / 80 / 80 / 79 | `accelerator = Accelerator(device_placement=False, fp16=args.fp16)` | `accelerator = Accelerator(device_placement=False, mixed_precision=('fp16' if args.fp16 else 'no'))` | Story 1.6 (stack.md patch 14): accelerate 0.20.3 removed the `fp16` kwarg — every training/inference launch died at startup (caught by the first calibration run, 2026-10-27); `mixed_precision='no'` keeps the fp32 recipe identical and `--fp16` is never passed; the `accelerator.use_fp16` reads elsewhere are kept because 0.20.3 still ships the attribute |
| Dockerfile | ENV block | (absent) | `ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | Story 1.6 (stack.md patch 15): expandable-segments allocator; calibration showed OOMs driven by reserved-but-unallocated fragmentation (1.40 GiB in the pre-mb16 eval-128 OOM); with it, 16×4 fits with the worst-case `--debug` full-padding probe at 7,757 MiB; allocation-layout change only, math identical |

### Story 1.5 record (2026-10-27, dogbench-gpu)

| Item | Value |
|------|-------|
| Scope | stack.md patches 1, 2, 3, 4, 5, 6, 10 + Makefile parts of 11/12 (staging, abort guards, sha echo, image-only `clean`); patches 7–9 were story 1.3, variant directories were story 1.4 |
| Verification | `make -n` inspection of all four targets; per-target container wiring dry-runs (staging + path assertions, no training); `py_compile` on both patched files; `merge.py` fixture run against a synthetic `redial/` + `save/redial/` tree; guard tests (existing output → abort before docker starts; `make clean` leaves `runs/` and `save/` untouched) |
| Image rebuilt 2026-10-27 | `make build` from this branch (pip layers cached): `unicrs:baseline` `efdc04315ef5` → `bfa428184794` so the baked `/app/src` carries patches 5 and 6; smoke re-passed (`cuda=True`, same versions). **Stage runs before story 1.6 must use the rebuilt image** — the stage targets execute the image's code copy, not the host working tree |
| Effective batches | unchanged by this story: pre 16×4 / conv 2×4 / rec 16×4 = README effective 64 / 8 / 64; story 1.6 recalibrates micro-batches for the 8 GB card and commits the result |
| Expected stage outputs | stage 5 → `runs/unicrs-prompt-pre/best/model.pt`; stage 6 → `runs/unicrs-conv/best/model.pt` + `save/redial/unicrs-conv_{train,valid,test}.jsonl` (70,586 lines total); stage 7 → `runs/unicrs-rec/best/model.pt` + merged jsonl under `save/redial_gen/` |
| KV patch status | applied provisionally; story 1.6 must confirm identical greedy outputs on 64 test dialogues with and without it, else revert |

### Story 1.6 record (2026-10-27, dogbench-gpu)

| Item | Value |
|------|-------|
| Machine | dogbench-gpu: RTX 4060 8 GB (8,188 MiB total), driver 595.99.02 / CUDA 13.2, kernel 7.0.0-38-generic, image `138b2f8823ff` (rebuilt twice during this story: patch 13, patch 14) |
| Reboot check (SPEC Open Question) | unattended-upgrades enabled but `Automatic-Reboot` commented out (default **false**) → no unattended reboots. `/var/run/reboot-required` was present 2026-10-27 (kernel `linux-image-7.0.0-38-generic`, `linux-base`); owner rebooted. First boot on the new kernel lost the GPU: this host uses per-kernel prebuilt modules and `linux-modules-nvidia-595-open-7.0.0-38-generic` had not been pulled in; fixed by installing it (+ second reboot). The accompanying `apt full-upgrade` moved the driver 595.91.07 → **595.99.02**. Post-fix verify: `nvidia-smi` OK; container `cuda=True`. Lesson for future kernel updates: check the matching `linux-modules-nvidia-*` package before rebooting |
| HF cache | warmed before calibration: 816 MB (`microsoft/DialoGPT-small`, `roberta-base`; tokenizer + weights), `ryan`-owned via the patch-13 `--user` pattern |
| Data manifests | re-verified 2026-10-27 before any calibration run: `data/redial` 17/17 OK, `data/redial_pre` 3/3 OK |
| Calibration runs | `--max_train_steps 50`, identical recipe flags to the stage targets, data staged the same way, VRAM sampled at 500 ms (`vram.csv` per label), logs under `runs/logs/calib-<label>.log` (see table below). **train_rec substitution:** calibrated with `--dataset redial` (mask variant) instead of `redial_gen` — merged data needs stage-6 generated files that don't exist yet; without `--use_resp` the rec batches are identical, so timing/memory transfer |

#### Calibration runs (CAP-6)

| Label | Script | micro×accum (eff.) | eval bs | Result | s/step | Peak VRAM | Notes |
|-------|--------|--------------------|---------|--------|--------|-----------|-------|
| pre-mb64 | train_pre | 64×1 (64) | 128 | **OOM** in train forward | — | 7,789 MiB | attempt 1; OOM on the first training step; log `calib-pre-mb64.log` |
| pre-mb32 | train_pre | 32×2 (64) | 128 | **OOM** in train forward | — | 7,805 MiB | OOM again on the first training step — ~7.3 GiB allocated by PyTorch at the first forward (fixed cost: models + full-graph R-GCN + prompt-extended attention); log `calib-pre-mb32.log` |
| pre-mb16 | train_pre | 16×4 (64) | 128 | **train OK, eval 128 OOM** | 2.77 s/step | 7,683 MiB | all 50 train steps completed (2:16, loss 14.57); OOM in the full valid eval forward at eval bs 128 (5.88 GiB allocated + 1.40 GiB reserved/fragmented); log `calib-pre-mb16.log` |
| pre-mb16-e64 | train_pre | 16×4 (64) | 64 | **complete** | 2.78 s/step | 7,621 MiB (train) | full run OK (exit 0). Phase peaks (vram.csv, timestamped): train 7,621 / valid eval @64 5,529 / test eval @64 5,831 MiB. Timings: 50 steps 2:16; valid 12,395 @64 = 2:41; test 15,704 @64 = 3:23. Train peak = 97.7% of usable → margin too thin for the full 5-epoch run (per-epoch shuffle) → step down to micro 8 |
| pre-mb8 | train_pre | 8×8 (64) | 64 | **complete** | 3.99 s/step | 7,083 MiB | safe but 44% slower per step than 16×4 (6,933 train / 7,083 eval peak); fixed floor ≈ 6.5 GiB (params+grads+Adam) dominates → halving micro-batch buys little memory for a big throughput loss |
| pre-mb16-x | train_pre | 16×4 (64) | 64 | **complete** | 2.75 s/step | 7,377 MiB | 16×4 + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; phase peaks train 7,375 / evals 7,377; best throughput, headroom 5.6% |
| pre-mb16-x-wc | train_pre | 16×4 (64) | 64 | **complete (worst case)** | — | 7,757 MiB | `--debug` pads every batch to `max_length` → absolute memory ceiling of this config; it **fits** (99.4% of usable) ⇒ no real batch can OOM 16×4+X; real-run peak remains 7,377 (94.5%) |

**Stage 5 chosen config (story 1.6):** micro 16 × accum 4, eval 64, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; measured 2.75 s/step → projection 8,710 steps ≈ 6.7 h + 5×valid (2:41) + 1×test (3:23) ≈ **7.0 h**. Fallback (owner may prefer at go/no-go): 8×8 = 3.99 s/step, peak 7,083 MiB (90.8%), ≈ 10 h.

<!-- story-1.6-calibration-results: appended as runs complete -->

| conv-mb4 | train_conv | 4×2 (8) | 16 | **complete** | 0.58 s/step | 6,353 MiB | 50 steps ≈ 29 s (conv effective batch 8 is small); phase peaks: train 4,691 / valid eval 5,253 / test eval 6,353; evals ≈ 1.16 s/batch @16 (valid 6,253 = 7:37, test 7,978 = 9:37); projection ≈ 11.3 h train + ~1.4 h evals ≈ 12.8 h |
| conv-mb8-e32 | train_conv | 8×1 (8) | 32 | **train OK, eval 32 OOM** | 0.46 s/step | 7,667 MiB | all 50 train steps at micro 8 completed (23 s — 21% faster than 4×2); eval forward at bs 32 requested a single 1.47 GiB block → OOM; eval 16 is the ceiling |
| conv-mb8 | train_conv | 8×1 (8) | 16 | **complete (chosen)** | 0.48 s/step | 6,449 MiB | clean end-to-end run; phase peaks: train 6,447 / valid 6,449 / test 6,449; durations: 50 steps 24 s, valid 6,253@16 = 7:36, test 7,978@16 = 9:46. **Stage 6 chosen config:** 8×1, eval 16 → 70,445 steps × 0.48 s ≈ 9.4 h + 10×valid + 1×test ≈ 1.4 h ≈ **10.8 h** (vs 4×2 ≈ 12.8 h; eval 32 impossible — 1.47 GiB single block OOM) |
| rec-mb16 | train_rec | 16×4 (64) | 64 | **complete (chosen)** | 2.70 s/step | 7,437 MiB | clean end-to-end; phase peaks train 7,435 / valid 7,437 / test 7,437; evals fast (valid 6,253 = 62 s, test 7,978 = 94 s). **Stage 7 chosen config:** 16×4, eval 64 → 4,402 steps × 2.70 s ≈ 3.3 h + 5×(valid+test) ≈ 13 min ≈ **3.5 h**; same 200+200 padding caps as pre ⇒ worst-case bound proven by the pre-mb16-x-wc probe (7,757 MiB fits) |
| kv-on | infer_conv (64 test dialogues) | — (eval 16) | 16 | **complete** | 0.82 s/batch | 3,127 MiB | image `unicrs:baseline` (patch 6 in); 4 batches in 3.3 s; 56 samples logged; output sha256 `3b53499e…` |
| kv-off | infer_conv (64 test dialogues) | — (eval 16) | 16 | **complete** | 7.0 s/batch | 5,087 MiB | image `unicrs:kvoff` = same tree, patch 6 reverted (only difference, verified by diff); 28 s for the same 4 batches; output **byte-identical** → patch 6 CONFIRMED, generation ~8× faster |

### Projections (CAP-6, from the calibration measurements above)

| Stage | Chosen config | Work | Projected wall-clock |
|-------|---------------|------|----------------------|
| 5 — train_pre | 16×4, eval 64, alloc-conf | 8,710 steps × 2.75 s + 5×valid (2:41) + 1×test (3:23) | **≈ 6.9 h** |
| 6 — train_conv | 8×1, eval 16, alloc-conf | 70,445 steps × 0.48 s + 10×valid (7:36) + 1×test (9:46) | **≈ 10.8 h** |
| 6 — infer_conv ×3 | eval 16, KV patch on | 70,586 samples ≈ 4,412 batches × 0.85 s + 3× model load | **≈ 1.1 h** |
| 7 — merge + train_rec | 16×4, eval 64, alloc-conf | merge (minutes) + 4,402 steps × 2.70 s + 5×(valid 62 s + test 94 s) | **≈ 3.5 h** |
| **Total (stages 5–7)** | | | **≈ 22.3 GPU-hours** (vs the pre-calibration estimate 12–21 h; conv training is the long pole as predicted; without the KV patch, infer alone would add ~8 h) |

### Owner go/no-go (CAP-6 gate)

**GO** — owner verdict given 2026-10-28 in the working session, immediately after reviewing the calibration record and PR #8 ("go + merge. Do not implement the story 1.7 yet"):
- approved the full stages 5–7 run at the chosen configs (≈ 22.3 GPU-hours projected);
- merged fork PR #8 himself via the agent (merge commit `026bc11`);
- explicitly instructed that story 1.7 must **not** be started yet — launch waits for his separate go.

Recorded on ConvRecX issue #12 (comment + close): https://github.com/kieusontungwork-oss/ConvRecX/issues/12

**2026-10-30 — hold lifted, stage 5 started.** Owner gave the separate go in the working session ("proceed story 1.7 on dogbench-gpu"). Launch: `make stage5` from a clean checkout of this commit, no make-variable overrides, in tmux on dogbench-gpu; log at `runs/logs/stage5-*.log` starting with the commit sha. Completion bookkeeping (wall-clock actual, output checks, laptop copy) follows in a later session per the story AC.

**2026-10-31 — stage 6 started (story 1.8).** Covered by the standing GO of 2026-10-28 (stages 5–7 at chosen configs); owner instructed launch in the working session. `make stage6` (train_conv + 3-split infer_conv) from a clean checkout of this commit, in tmux on dogbench-gpu, no make-variable overrides; log `runs/logs/stage6-*.log` starting with the commit sha. Projection ≈ 11.9 h (10.8 h train @ 0.48 s/step × 70,445 steps + 1.1 h inference over 70,586 samples). Completion bookkeeping follows per the story AC; closes as issue #14.

**2026-10-31 — stage 6 first launch OOMed; fallback to calibrated conv-mb4 (4×2).** The 8×1 launch (commit `4c36fee`) died at optimizer step ~5,376/63,450 (still epoch 0, 42 min in): `CUDA out of memory. Tried to allocate 586.00 MiB` (max-length response batch: 8 × 183 × 50,257-vocab logits) with 7.30 GiB already allocated, 123 MiB free, only 54 MiB reserved-unallocated (not fragmentation). Calibration's 50-step mb8 probe peaked at 6,449 MiB and never sampled a max-length batch — the full run's steady state ran ~850 MiB hotter. Decision: fall back to the calibrated **conv-mb4 (4×2, eval 16)** — effective batch 8 unchanged (identical optimizer math), measured peaks train 4,691 / valid 5,253 / test 6,353 MiB ⇒ worst-case spike at micro 4 is ~293 MiB, ample headroom; cost ≈ +21% wall-clock (0.58 vs 0.48 s/step, ≈ 12.7 h vs 10.8 h projected). Recovery: deleted the empty partial `runs/unicrs-conv/` (no checkpoint written; crash predates the first epoch's valid pass). Makefile patched accordingly (warmup 6,345 kept — optimizer-step based); relaunch from this commit.

**2026-11-01 — stage 7 started (story 1.9).** Covered by the standing GO of 2026-10-28 (stages 5–7 at chosen configs); owner instructed launch in the working session. `make stage7` (merge.py → `redial_gen` dataset → `train_rec` 16×4) from a clean checkout of this commit, in tmux on dogbench-gpu, no make-variable overrides; log `runs/logs/stage7-*.log` starting with the commit sha. Projection ≈ 3.5 h (merge in minutes + 4,402 steps × 2.70 s + 5×(valid+test) evals); rec 16×4 carries the proven worst-case padding bound (7,757 MiB fits). Per the story AC, the merged files under `save/redial_gen/` get their own MANIFEST at completion. Closes as issue #15.

## Baseline freeze (story 1.10, 2026-11-01)

Stage 7 completed EXIT_CODE=0. Best epoch by valid loss = **2** (6.6980). Test metrics at that epoch, vs Wang et al., KDD 2022 (UniCRS, ReDial) and the ±15% parity bands:

| Metric | Ours (test, epoch 2) | Paper | Band ±15% | Δ vs paper | Gate |
|---|---|---|---|---|---|
| Recall@1 | **0.0475** | 0.051 | [0.0434, 0.0586] | −6.9% | ✅ PASS |
| Recall@10 | **0.2146** | 0.224 | [0.1904, 0.2576] | −4.2% | ✅ PASS |
| Recall@50 | **0.4181** | 0.428 | [0.3638, 0.4922] | −2.3% | ✅ PASS |

**GATE: PASS (3/3).** Also at epoch 2: MRR@10 0.0917, NDCG@10 0.1204, test loss 7.1707. Every epoch's valid/test metrics are in the report JSON (`_bmad-output/implementation-artifacts/baselines/unicrs-baseline.json`, ConvRecX).

- **Run commits** (log line 1 of each stage log): stage 5 `4953703`, stage 6 `8e93dd7`, stage 7 `6590274`; all from clean checkouts of `main`, no make-variable overrides, tmux on dogbench-gpu (RTX 4060 8 GB, image `unicrs:baseline`).
- **Machine per stage:** all three training stages ran on dogbench-gpu; stages 0–4 data prep on dogbench-gpu (story 1.4 scratch run) after the laptop-built image (stories 1.1–1.3).
- **Data manifests:** `data/redial/MANIFEST.sha256` + `data/redial_pre/MANIFEST.sha256` (story 1.4) and `save/redial_gen/MANIFEST.sha256` = `716964a8f809a9ac4fbf8c64a0f42809edb38d989ba95e51925e0f7de8ba6612` (this story).
- **Actual vs projected hours:** stage 5 5.83/6.9 h, stage 6 13.20/12.8 h (mb4 fallback after mb8 OOM), stage 7 2.20/3.5 h — full rows in Wall-Clock Actuals above. Projection bias note: all step counts were ~10–20% high (counts taken before loader filtering).
- **Final versions:** image `unicrs:baseline` (id `44b2cfb9d1e1`, lock rebuilt byte-identical), `requirements.lock` 74 packages, Makefile as of this commit.
- **Tag:** this provenance-only commit is tagged **`unicrs-baseline-v1`**.



| Item | Value |
|------|-------|
| Base image | `nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04@sha256:f4d8e1264366940438f0353da6f289c7bef069d993d111f8106086ccd18c4a30` |
| `requirements.lock` | full transitive freeze: 74 packages (incl. loguru 0.7.3, nltk 3.10.4, wandb 0.31.0); `--extra-index-url` (cu121) and `--find-links` (pyg) kept; `+cu121` / `+pt21cu121` local versions kept |
| Reproduction check | image rebuilt from the lock alone; `pip freeze` inside the rebuild is **byte-identical** to the captured environment (74/74) |
| Smoke (`make smoke`) | imports torch, transformers, accelerate, torch_geometric, torch_scatter, torch_sparse, loguru, nltk, wandb, numpy, tqdm; `torch=2.1.2+cu121 transformers=4.30.2 accelerate=0.20.3 torch_geometric=2.4.0 numpy=1.26.2 tqdm=4.66.1 cuda=True` |
| Image | `unicrs:baseline`, id `efdc04315ef5`, 13.3 GB unpacked |
| Fallback | `docker save \| gzip` → `~/NTU_Projects/unicrs-image-backup/unicrs-baseline-2026-10-26.tar.gz` (+ `.sha256`); laptop copy pending the dogbench→laptop backup key (Day-0 step 6) |
| wandb note | wandb 0.31.0: GitPython, sentry-sdk, prometheus-client, setproctitle are optional extras and not installed; `WANDB_MODE=disabled` needs none of them |
| Host note | `make smoke` / builds run with `--gpus all`; the NVIDIA MOTD banner in container stdout is harmless and must not be parsed by scripts |

## Wall-Clock Actuals

| Stage | Start | End | Duration | Notes |
|-------|-------|-----|----------|-------|
| Stage 2: Download | | | | |
| Stage 3: KG extract | | | | |
| Stage 4: Data prep | 2026-10-26 | 2026-10-26 | ~2 min | Story 1.4: pre variant from `process.py`, scratch run on dogbench-gpu |
| Stage 5: Prompt pre | 2026-10-30 16:04 | 2026-10-30 21:53 | 5 h 50 m | Story 1.7: commit `4953703`, log `runs/logs/stage5-20261030-160425.log` (EXIT_CODE=0); 6,945 steps @ 2.77 s/it, peak VRAM 7,737 MiB; vs 7.0 h projection — faster because real steps 6,945 < projected 8,710 (projection assumed unfiltered train size); best epoch 4 valid loss 1.920, test R@1 0.566 / R@10 0.906 / R@50 0.929, MRR@10 0.705 |
| Stage 6: Conv train | 2026-10-31 00:53 | 2026-10-31 13:26 | 12 h 33 m | Story 1.8 attempt 2 (conv-mb4 4×2 fallback after the mb8 OOM, see 2026-10-31 note above; attempt 1 lost 43 min): commit `8e93dd7`, log `runs/logs/stage6-20261031-005310.log` (EXIT_CODE=0); 63,450 steps @ ~0.60 s/step + 10×valid (≈7:40) + final test; best = epoch 8 by BLEU@1 (0.2013), valid loss min 0.4313 @ epoch 7; vs mb4 projection 12.8 h ✓; final test: BLEU@1 0.192, dist@2 0.284, item_ratio 0.465, loss 0.437 (best ckpt) |
| Stage 6: Inference | 2026-10-31 13:26 | 2026-10-31 14:04 | 39 m | infer_conv ×3 (KV patch on): 63,491 lines (train 50,757 / valid 5,647 / test 7,087), every line has a non-empty `pred`; vs 1.1 h projection. **Delta vs AC's 70,586:** actual equals the run's own logged `sent_cnt` per split exactly — the projection-era count (~10% high, same bias as train steps 70,445 projected vs 63,450 actual) evidently counted turns before the loader's filtering; flagged to owner on issue #14 |
| Stage 7: Rec train | 2026-11-01 21:22 | 2026-11-01 23:34 | 2 h 12 m | Story 1.9: commit `6590274`, log `runs/logs/stage7-20261101-212223.log` (EXIT_CODE=0); merge minutes + 2,650 steps @ ~2.73 s/it + 5×(valid+test); vs 3.5 h projection (real steps 2,650 < projected 4,402 — the rec dataset derives from the actual 63,491 conv outputs); best = epoch 2 by valid loss (6.6980); `save/redial_gen/` kept with own MANIFEST (`716964a8…`) |
| **Total** | | | | |

## Data Artifacts

| Artifact | Path | Size | Checksum |
|----------|------|------|----------|
| DBpedia ttl | data/dbpedia/mappingbased-objects_lang=en.ttl.bz2 | ~400 MB | (sha256) |
| ReDial sub-KG | data/redial/subkg.json | | |
| Tokenized data | src/data/redial/*.pkl | | |
| ReDial mask variant | data/redial/*_data_processed.jsonl | 70,586 lines (56,355/6,253/7,978) | data/redial/MANIFEST.sha256 |
| ReDial pre variant | data/redial_pre/*_data_processed.jsonl | 139,557 lines (111,458/12,395/15,704) | data/redial_pre/MANIFEST.sha256 |

### Story 1.4 run record (2026-10-26, dogbench-gpu)

| Item | Value |
|------|-------|
| Command | `uv run --isolated --no-project --python 3.10 --with tqdm==4.66.1 python process.py` |
| Python | 3.10.22 (uv-managed) |
| tqdm | 4.66.1 |
| Input | scratch copy of `data/redial/` (`*_data_dbpedia.jsonl`, `entity2id.json`) |
| Output lines | train 111,458 / valid 12,395 / test 15,704 (total 139,557) |
| `item_ids.json` | byte-identical to `data/redial/item_ids.json` (`cmp` clean); 6,281 items |
| Manifests | 17 tracked files in `data/redial/`, 3 files in `data/redial_pre/`, both `LC_ALL=C` sorted, `sha256sum -c` clean |
| Post-merge check | Fresh clone `3a4c8b7` on dogbench-gpu: `sha256sum -c` clean in both folders (2026-10-26) |

## Checkpoints

| Checkpoint | Path | Size |
|------------|------|------|
| Prompt pre | runs/unicrs-prompt-pre/ | |
| Conv | runs/unicrs-conv/ | |
| Rec | runs/unicrs-rec/ | |

## Generated Files

| File | Path |
|------|------|
| Train jsonl | save/redial/unicrs-conv_train.jsonl |
| Valid jsonl | save/redial/unicrs-conv_valid.jsonl |
| Test jsonl | save/redial/unicrs-conv_test.jsonl |
| Merged rec files (stage 7) | save/redial_gen/{train,valid,test}_data_processed.jsonl |

> Names changed by story 1.5: `infer_conv.py:165` derives the output prefix from
> `--prompt_encoder`'s parent folder (`unicrs-conv`), replacing the earlier
> `dialogpt_*` expectation; merge consumes exactly that prefix.
## INSPIRED data (FaithCRS second-dataset test, 2026-12-07)

**Built with** `data/dbpedia/build_inspired.sh` on branch `feature/inspired`, at commit `26d4225`. The script runs the fork's own scripts in a scratch copy, each from its own folder, with `PYTHONHASHSEED=0`, under Python 3.10 and tqdm 4.66.1 via uv:
1. `extract_kg.py`;
2. `inspired/extract_subkg.py` and `remove_entity.py`;
3. `src/data/inspired/process.py` (pre variant) and `process_mask.py` (recommendation variant).

**The dump:** DBpedia `mappingbased-objects_lang=en.ttl.bz2`, 2021.09.01, the version the README links. It is 184,003,910 bytes, with sha256 `03534db8234f699d998dcca775154691f558f1a139c0c43b7f0e9fe325cbe47a`, matching DBpedia Databus.
- `downloads.dbpedia.org` refused connections. The file came from the Wayback Machine capture of the same URL (20250122030026) and was verified against the Databus sha256.
- **Deviation:** `data/dbpedia/prefilter_kg.py` first keeps only the dump lines whose head is a seed movie or a 1-hop tail of one, after `extract_kg`'s own line filter. Those are the only lines the 2-hop `extract_subkg` walk reads, so the sub-KG is unchanged and `extract_kg.py` fits in memory.

**Check that the dump and method reproduce the authors' KG** (`build_inspired.sh <dump> redial-check`):
- ReDial's sub-KG was rebuilt from the same dump and compared with the committed `data/redial` by names.
- Entities: 31,161 rebuilt vs 31,161 committed, none on either side only.
- Relations: equal.
- Edges: 105,364 vs 105,364, none on either side only.
- **MATCH.**

**INSPIRED result** (2 min 39 s, peak RSS 56 MB):
- 1,472 seed movies, 9,066 hop-1 tails, 60,323 dump lines kept.
- KG: 17,320 entities and 13 relations (12 plus `self_loop`).
- `item_ids.json`: 1,472 in the pre variant (every linked movie) and 1,123 in the recommendation variant (movies a recommender turn links).
- `process_mask.py` reported 405 movie names not found in their turn's text, which are left unmasked as in the fork.
- Processed lines (recommendation / pre): train 8,607 / 16,982, valid 1,039 / 2,053, test 1,059 / 2,089.
- Samples, read with ConvRecX's AD-10 reader: train 2,094, valid 273, test 256. The dialogues are exactly 801 / 99 / 99.

**Folders:**
- `data/inspired/`: the raw splits and scripts, the KG files, `*_data_dbpedia.jsonl`, the recommendation variant and its `item_ids.json`, sealed with `MANIFEST.sha256`.
- `data/inspired_pre/`: the pre variant's 3 split files and its `item_ids.json`, sealed.
