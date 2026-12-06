# The Shallow-Router Paradox

**Diagnostic Suite for Risk-Controlled Conditional Computation Under Long-Tail Rarity & Aleatoric Ambiguity**

This repository accompanies the PhD research pitch and 1-week single-GPU diagnostic study investigating a core architectural failure mode in input-adaptive deep learning: **when shallow early-exit routers decide which inputs deserve deep computation, they achieve strong average FLOP savings and pass marginal risk bounds while silently collapsing recall on rare, depth-recoverable tail events—and wasting deep compute on irreducible aleatoric noise.**

---

## Included Research Documents

- **[docs/phd_research_pitch.md](./docs/phd_research_pitch.md)** — Supervisor-ready 2-page PhD research pitch framed for core ML venues (ICLR / ICML / NeurIPS).
- **[docs/diagnostic_experiment_blueprint.md](./docs/diagnostic_experiment_blueprint.md)** — Full 7-day experimental protocol, formal metrics (`PTKR`, `ACWR`, `RTER`), and falsification decision matrix.

---

## Repository Structure

```text
shallow-router-paradox/
├── docs/
│   ├── phd_research_pitch.md
│   └── diagnostic_experiment_blueprint.md
├── configs/
│   ├── cifar100_lt.yaml              # Track A: CIFAR-100-LT (rho=100) + Aleatoric Probe
│   └── kvasir_capsule.yaml           # Track B: Video-disjoint Kvasir-Capsule stress test
├── src/
│   ├── utils.py                      # Determinism, bf16/fp16 Colab AMP, atomic Drive saves
│   ├── data/
│   │   ├── cifar_lt.py               # Exponential CIFAR-100-LT + CIFAR-100-C / synthetic sev-5 blur & noise
│   │   └── kvasir_capsule.py         # Strictly video-disjoint splits + Reduced mucosal view aleatoric tag
│   ├── models/
│   │   ├── multi_exit_vit.py         # timm ViT-Small / ViT-Tiny exits at {3, 6, 9, 12} + Logit Adjustment
│   │   ├── multi_exit_convnext.py    # timm ConvNeXt-Tiny exits at stages {1, 2, 3, 4}
│   │   └── voc_gate.py               # Counterfactual Value-of-Compute (VoC) MLP gate
│   ├── routing/
│   │   ├── scorers.py                # MSP, Entropy, Per-Exit Temp Scaling, Oracle Counterfactual
│   │   ├── conformal.py              # Marginal Conformal Risk Control (monotone upper-envelope solver)
│   │   └── metrics.py                # PTKR, ACWR, RTER, Stratified ECE, 4-outcome audit, cluster bootstrap
│   └── plotting/
│       └── figures.py                # Generates Figures 1–3 (vector PDF + 300 DPI PNG)
├── scripts/
│   ├── train_backbone.py             # Train frozen-exit (Regime A), joint (Regime B), or static ViT-Tiny
│   ├── cache_logits.py               # One-pass feature/logit caching for fast routing iterations
│   ├── train_voc_gate.py             # Train unweighted & tail-weighted counterfactual VoC gates (<30s)
│   └── evaluate_routing.py           # Full routing sweep, Marginal CRC, bootstrap CIs & Figures 1–3
├── tests/
│   └── test_routing_math.py          # Synthetic paradox invariants + CRC bound unit tests
└── notebooks/
    └── colab_runner.ipynb            # Turnkey Google Colab AI Pro (L4/A100) + Google Drive runner
```

---

## Google Colab AI Pro Quickstart

1. Upload this entire `shallow-router-paradox/` folder to your Google Drive at `MyDrive/shallow-router-paradox` (or push to GitHub and clone inside Colab).
2. Open **`notebooks/colab_runner.ipynb`** in Google Colab.
3. Select **Runtime → Change runtime type → A100 GPU or L4 GPU** (automatic `bf16` mixed precision is built in).
4. Execute cells sequentially:
   - **Unit check:** `python -m pytest -q tests/test_routing_math.py`
   - **Track A (Days 2–3 & Day 6):** Trains `ViT-Small` + static `ViT-Tiny` on `CIFAR-100-LT` ($\rho=100$), caches logits/features to Drive, trains the prototype Counterfactual VoC gate, and outputs **`fig1_hidden_collapse_frontier.pdf`**, **`fig2_stratified_depth_and_confidence.pdf`**, and **`fig3_four_outcome_audit.pdf`**.
   - **Track B (Days 4–5):** Point `configs/kvasir_capsule.yaml` to the downloaded Kvasir-Capsule release (`https://osf.io/dv2ag/`)—extract to Colab's local NVMe (`/content/kvasir_capsule`) for fast reads while persisting outputs to Drive.

---

## Core CLI Pipeline (Terminal / Colab Shell)

```bash
# 1. Train multi-exit ViT-Small (Regime A: Logit-Adjusted trunk -> frozen exits)
python scripts/train_backbone.py \
  --config configs/cifar100_lt.yaml \
  --backbone vit_small_patch16_224 \
  --regime frozen \
  --loss-type logit_adjusted

# 2. Train static compute-floor baseline (ViT-Tiny)
python scripts/train_backbone.py \
  --config configs/cifar100_lt.yaml \
  --backbone vit_tiny_patch16_224 \
  --regime static \
  --loss-type logit_adjusted

# 3. Cache Cal & Test logits/features once
RUN_DIR=outputs/cifar100_lt/vit_small_patch16_224_frozen_logit_adjusted_seed42
python scripts/cache_logits.py --run-dir "$RUN_DIR"

# 4. Train Counterfactual Value-of-Compute (VoC) gates (<30s)
python scripts/train_voc_gate.py --config configs/cifar100_lt.yaml --run-dir "$RUN_DIR"

# 5. Evaluate MSP, Entropy, Temp-Scaled MSP, Marginal CRC, VoC Gate & Oracle -> Figures 1–3
python scripts/evaluate_routing.py \
  --config configs/cifar100_lt.yaml \
  --run-dir "$RUN_DIR" \
  --static-baseline outputs/cifar100_lt/vit_tiny_patch16_224_static_logit_adjusted_seed42/static_baseline.json
```
