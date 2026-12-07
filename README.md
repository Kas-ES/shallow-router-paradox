# The Shallow-Router Paradox (v2 — Leak-Free 5-Way Suite)

**Diagnostic Suite for Risk-Controlled Asymmetric Routing, Early Exits & Model Cascades Under Long-Tail Rarity and Unseen Corruptions**

This repository accompanies the PhD research pitch and pre-study investigating when input-adaptive inference (shared-trunk Early-Exit Networks vs. decoupled Two-Stage Model Cascades) fails under realistic long-tail prevalence, unseen aleatoric corruptions, and cross-patient distribution shift.

---

## Included Research Documents

- **[docs/project_explainer.md](./docs/project_explainer.md)** — Plain-language guide to the aim, intuition, leak-free methodology, and PhD trajectory (for readers outside the adaptive-inference ML niche).
- **[docs/phd_research_pitch.md](./docs/phd_research_pitch.md)** — Focused 2-page core-ML PhD research pitch (ICLR / ICML / NeurIPS) on *Risk-Controlled Asymmetric Routing & Cascades for Non-Stationary Streams*.
- **[docs/diagnostic_experiment_blueprint.md](./docs/diagnostic_experiment_blueprint.md)** — Experimental design, metrics (`PTKR`, `ACWR`, `RTER`), and falsification matrix.

---

## Key Methodological Safeguards (v2)

1. **Strict 5-Way Disjoint Splits (`Train / Val / Cal_Fit / Cal_CRC / Test`):** Checkpoint selection uses `Val` only (balanced accuracy across exits after warmup); temperature scaling $T_\ell$ and VoC gates fit strictly on clean `Cal_Fit`; Marginal CRC calibrates strictly on untouched clean `Cal_CRC` (preserving split-conformal exchangeability for `MSP`, `Temp-MSP`, `VoC`, and `Cascade`).
2. **Held-Out Unseen Corruptions:** VoC gates train strictly on clean `Cal_Fit` by default and are evaluated on completely unseen Test corruptions (`defocus_blur`, `frost`/`pixelate`, `motion_blur`/`fog`).
3. **Two-Stage Cascade & Static Floor Baselines:** Evaluates `ViT-Tiny` (`0.27` FLOPs) and the **2-Stage Cascade (`ViT-Tiny → ViT-Small`, `0.27 → 1.27` FLOPs)** directly alongside single-trunk early exits.
4. **Realistic Long-Tail Prevalence & Cluster Conformal Floor:** Reports both balanced and prevalence-matched long-tail (`~3.4%` Tail) metrics on `CIFAR-100-LT`, and explicitly logs the finite-patient cluster conformal resolution floor $1/(M_{\text{crc}} + 1)$ on `Kvasir-Capsule`.

---

## Google Colab AI Pro Quickstart

1. Push/sync this repo to GitHub (or upload to `MyDrive/shallow-router-paradox`).
2. Open **`notebooks/colab_runner.ipynb`** in Google Colab and select **A100 or L4 GPU**.
3. Run Cells 1–2 (`python -m pytest -q tests/test_routing_math.py`), then run **Track A (Cells A1–A5)** and **Track B (Cells B1–B2)**. Outputs persist safely to Google Drive under `outputs_v2/`.

---

## Core CLI Pipeline

```bash
# 1. Train & cache Static ViT-Tiny (compute floor + Stage 0 for 2-Stage Cascade)
python scripts/train_backbone.py --config configs/cifar100_lt.yaml --backbone vit_tiny_patch16_224 --regime static --loss-type logit_adjusted
python scripts/cache_logits.py --run-dir outputs/cifar100_lt/vit_tiny_patch16_224_static_logit_adjusted_seed42

# 2. Train converged Joint (or Frozen 35-ep) ViT-Small
python scripts/train_backbone.py --config configs/cifar100_lt.yaml --backbone vit_small_patch16_224 --regime joint --loss-type logit_adjusted

# 3. Cache Cal_Fit, Cal_CRC & Test -> Train all 4 leak-free VoC ablations -> Evaluate + 2-Stage Cascade + LT Prevalence
RUN_DIR=outputs/cifar100_lt/vit_small_patch16_224_joint_logit_adjusted_seed42
TINY_DIR=outputs/cifar100_lt/vit_tiny_patch16_224_static_logit_adjusted_seed42
python scripts/cache_logits.py --run-dir "$RUN_DIR"
python scripts/train_voc_gate.py --config configs/cifar100_lt.yaml --run-dir "$RUN_DIR"
python scripts/evaluate_routing.py --config configs/cifar100_lt.yaml --run-dir "$RUN_DIR" \
  --static-baseline "$TINY_DIR/static_baseline.json" --cascade-dir "$TINY_DIR"
```
