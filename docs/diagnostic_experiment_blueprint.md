# 1-Week Diagnostic Experiment Blueprint: Proving the Shallow-Router Paradox

> [!NOTE]
> **Goal of this 7-day sprint**
> Produce **clean, reproducible empirical proof** of the *Shallow-Router Paradox* on a single GPU (~10–15 total GPU hours) and generate **one killer composite figure** (plus a tidy public GitHub repository) to attach alongside [phd_research_pitch.md](./phd_research_pitch.md) when contacting core-ML PhD supervisors.

> [!IMPORTANT]
> **v2 Methodology Audit Upgrade (Implemented in Codebase):** Following an independent third-party audit, the codebase upgrades this initial 3-way draft to a **strict 5-way leak-free split** (`Train / Val / Cal_Fit / Cal_CRC / Test`), post-warmup balanced checkpoint selection across exits, 35-epoch frozen linear probes, clean-only $T_\ell$ and CRC filtering, **held-out unseen Test corruptions**, full 4-way VoC ablations (self-supervised disagreement vs. prob-only vs. supervised), a **2-stage model cascade baseline (`ViT-Tiny → ViT-Small`)**, and **prevalence-matched long-tail test evaluation** (`Tail ~3.4%`). See [README.md](../README.md) and [notebooks/colab_runner.ipynb](../notebooks/colab_runner.ipynb) for the exact v2 commands.

---

## 1. Falsifiable Hypotheses Under Test

This diagnostic study is engineered to test three sharply defined claims—not to chase state-of-the-art accuracy:

- **H1 — Asymmetric Tail Collapse under Marginal Risk Control:**  
  Across standard early-exit routers (Max Softmax Probability, Entropy, Post-Hoc Temperature Scaling, and Marginal Conformal Risk Control at tolerance $\alpha \in \{0.01, 0.02, 0.05\}$), sweeping thresholds yields large FLOP savings with $<2\%$ overall accuracy drop while triggering a **disproportionately severe spike in Premature Tail-Kill Rate (PTKR)** on rare classes that the full network $f_L$ classifies correctly.
- **H2 — Aleatoric Compute Waste vs. Depth-Recoverable Neglect:**  
  Confidence- and entropy-based routers cannot distinguish **irreducible aleatoric noise** (severe blur/noise or Kvasir-Capsule *Reduced mucosal view*, where both $f_\ell$ and $f_L$ fail) from **depth-recoverable tail errors** (where $f_\ell$ misclassifies a rare sample as a majority class, but $f_L$ flips it to the true rare class). As a result, they burn deep compute on unrecoverable noise while exiting early on recoverable tail inputs.
- **H3 — Proof-of-Concept Signal for Counterfactual Value-of-Compute (VoC) Routing:**  
  A tiny auxiliary routing head trained on a disjoint calibration split to predict **shallow-to-deep disagreement** ($z_\ell = \mathbb{I}[\hat{y}_\ell \neq \hat{y}_L]$, up-weighted on tail predictions) strictly improves the **Compute vs. Tail-Recall Pareto frontier** over MSP, Entropy, Temperature-Scaled MSP, and Marginal CRC—demonstrating that shallow representations retain actionable *disagreement signal* that scalar class confidence destroys.

---

## 2. Benchmark Pair & Strict Split Hygiene

Using **two complementary datasets** positions the experiment cleanly for core-ML venues (ICLR/ICML/NeurIPS) while leveraging your real clinical-stream credibility:

### Track A: Controlled Core-ML Benchmark — `CIFAR-100-LT` ($\rho = 100$) + `CIFAR-100-C`
- **Why this first:** Zero access friction, standard in core ML long-tail literature, trains in ~15–25 minutes on 1 GPU, and lets you cleanly control *both* class rarity and irreducible aleatoric degradation.
- **Construction:**
  - Exponentially imbalanced training set ($\rho = N_{\max}/N_{\min} = 100$: $500 \to 5$ training images per class across 100 classes).
  - Standard class-frequency stratification: **Head** ($>100$ train samples), **Medium** ($20\text{--}100$), **Tail** ($<20$).
  - **Aleatoric Probe Injection:** Append a controlled subset (e.g., 2,000 test images) from **CIFAR-100-C** at severity 5 (`defocus_blur` + `gaussian_noise`) to the evaluation stream so you can directly measure whether routers waste deep compute on unrecoverable noise!
- **Crucial Scientific Control (Do NOT skip!):** Train the full backbone $f_L$ with **Logit Adjustment** (Menon et al., ICLR 2021) as well as standard Cross-Entropy.
  - *Why:* If $f_L$ itself gets poor tail recall under naive CE, reviewers will argue early exits have nothing to lose. Ensuring $f_L$ achieves strong tail recall isolates **routing-induced tail collapse** cleanly!

### Track B: Real-World Streaming Stress Test — `Kvasir-Capsule` (Video-Disjoint)
- **Why this second:** Public wireless capsule endoscopy dataset (47,238 labeled frames across 43 videos; Smedsrud et al., *Scientific Data* 2021) that naturally contains all three regimes simultaneously:
  - **Trivial majority background:** *Normal clean mucosa* (~73% of labeled frames)
  - **Explicit real-world aleatoric noise:** *Reduced mucosal view* (bubbles, motion blur, debris)
  - **Rare high-stakes tail events:** *Ulcer, Angiectasia, Erosion, Blood - fresh, Lymphangiectasia, Erythema, Polyp*
- **Mandatory Split Hygiene:**
  - **NEVER split randomly at the frame level** (adjacent video frames are near-duplicates and leak completely).
  - Use **strict patient/video-disjoint splits** derived from the official `metadata.csv` video IDs: divide videos into `Train`, `Cal/Gate-Val`, and `Test` folds.
  - Inspect per-fold class presence in `metadata.csv` on Day 1: report both **(i) Binary Clinical Triage** (`Any-Pathology` vs. `Normal`, holding out `Reduced mucosal view` as a tagged aleatoric-waste probe) and **(ii) Multi-Class Stratified Tail Recall** over all rare classes represented in both train and test videos.

### Strict 3-Way Data Partition (Applies to Both Tracks)

| Partition | Purpose | Strict Isolation Rule |
| :--- | :--- | :--- |
| **`Train`** (~65–70%) | Fine-tune backbone $f_L$ and intermediate exit heads $\{f_\ell\}$ | Never used to fit temperature scaling, conformal thresholds, or the VoC router. |
| **`Cal / Gate-Val`** (~15%) | Fit per-exit temperatures $T_\ell$, calibrate Marginal CRC threshold $\tau_{\text{CRC}}$, and train the tiny VoC gate $g_\ell$ | Strictly disjoint videos (Kvasir-Capsule) / held-out samples (CIFAR-100-LT). |
| **`Test`** (~15–20%) | Final frozen evaluation of all Pareto curves, PTKR, ACWR, and calibration plots | Untouched until all hyperparameters and thresholds are locked. |

---

## 3. Architecture, Exit Topology & Baselines

Keep the backbone completely standard (`timm` pretrained weights) so the diagnostic effect cannot be blamed on custom modules.

### Backbones & Exit Placement
1. **Primary Backbone:** `vit_small_patch16_224` (12 Transformer blocks, ~22M params).
   - Attach exits at blocks $\ell \in \{3, 6, 9, 12\}$ (exact compute fractions: $0.25, 0.50, 0.75, 1.00$).
   - Each exit head: `LayerNorm(384) -> Linear(384, C)` on the `[CLS]` token (adds $<0.3\%$ FLOP overhead).
2. **Cross-Family Sanity Check (Day 5):** `convnext_tiny` (4 hierarchical stages, ~28M params), exits after stages $\{1, 2, 3, 4\}$ via `GlobalAvgPool -> LayerNorm -> Linear(d_s, C)`. Confirms the paradox is **architecture-family general**, not specific to ViTs.
3. **Static Compute Floor Baseline:** `vit_tiny_patch16_224` (~5.7M params, ~25% FLOPs of `vit_small`) trained with the exact same Logit-Adjusted recipe. Plotted as a fixed reference point on every Compute vs. Tail-Recall chart!

### Two Multi-Exit Training Regimes
Run both on Track A to pre-empt the classic reviewer question (*"What if you trained jointly?"*):
- **Regime A (Frozen-Trunk Probe Exits):** Fine-tune full backbone $f_L$ first, freeze trunk weights, train exits $\{3, 6, 9\}$. Isolates pure representation-depth insufficiency with zero gradient interference.
- **Regime B (Joint Multi-Exit Training):** Train trunk + all exits simultaneously via $\mathcal{L} = \sum_{\ell \in \{3,6,9,12\}} w_\ell \mathcal{L}_{\text{LA}}(f_\ell(x), y)$ with $w_\ell = \ell / 12$. Tests whether deep supervision fixes shallow tail collapse—or degrades full-depth tail accuracy via gradient conflict!

### Routing Baselines & Prototype VoC Gate

| Method | Exit Decision Rule at Depth $\ell < L$ | What Hypothesis It Tests |
| :--- | :--- | :--- |
| **1. MSP** | Exit if $\max_c p_\ell(c \mid x) \ge \tau$ | Standard naive early-exit baseline. |
| **2. Normalized Entropy** | Exit if $1 - H(p_\ell)/\log C \ge \tau$ | Standard uncertainty baseline. |
| **3. Temp-Scaled MSP** | Fit $T_\ell$ on `Cal` (min NLL); exit if $\max_c \text{softmax}(z_\ell / T_\ell)_c \ge \tau$ | Tests whether standard calibration fixes tail collapse (extends Kubaty et al., ICML 2026 to long-tail). |
| **4. Marginal CRC (Jazbec et al., 2024)** | Pick smallest $\tau_{\text{CRC}}$ on `Cal` guaranteeing finite-sample marginal disagreement/error $\le \alpha \in \{0.01, 0.02, 0.05\}$ | **Crucial test of H1:** shows marginal risk control passes globally while silently destroying tail recall! |
| **5. Prototype VoC Gate (New)** | Tiny 2-layer MLP $g_\ell([h_\ell(x), p_\ell(x), H(p_\ell)]) \to \hat{q}_\ell \in [0, 1]$ trained on `Cal` to predict **tail-weighted depth disagreement** $z_\ell = \mathbb{I}[\hat{y}_\ell \neq \hat{y}_L]$; exit if $\hat{q}_\ell \le \tau$ | **Tests H3:** does predicting *whether $f_L$ disagrees with $f_\ell$* beat confidence routing and avoid aleatoric waste? |
| **6. Oracle Counterfactual Gate** | Exit at earliest $\ell$ where $\hat{y}_\ell(x) = \hat{y}_L(x)$ | Theoretical ceiling for how much compute can be saved with zero PTKR. |

> [!TIP]
> **Implementation nuance for the Prototype VoC Gate (Method 5):**
> Notice that the training target $z_\ell(x) = \mathbb{I}[\hat{y}_\ell(x) \neq \hat{y}_L(x)]$ is **self-supervised from the full model** (requiring zero extra labels on unlabeled frames!)—and you can compare two variants on Day 6:
> 1. **Unweighted Disagreement VoC:** binary cross-entropy against $\mathbb{I}[\hat{y}_\ell \neq \hat{y}_L]$
> 2. **Asymmetric Tail-Weighted VoC:** weight positive disagreement examples by $w_{\text{tail}} \in \{5, 10\}$ whenever $\hat{y}_L(x) \in \mathcal{Y}_{\text{tail}}$ (or when $f_L$ predicts positive pathology on Kvasir-Capsule).

---

## 4. Exact Metrics & The 3 Diagnostic Figures

### Four Core Quantitative Metrics
Let $\ell^*(x) \in \{3, 6, 9, 12\}$ denote the exit depth chosen for input $x$, and $\hat{y}_{\ell}(x)$ the prediction at depth $\ell$:

1. **Relative Compute ($\bar{C}$):** Mean GFLOPs (or normalized exit depth $\mathbb{E}[\ell^*(x)/L] \in [0.25, 1.0]$).
2. **Premature Tail-Kill Rate ($\text{PTKR}$):**
   $$\text{PTKR}(\tau) = P\Big(\ell^*(x) < L \;\wedge\; \hat{y}_{\ell^*}(x) \neq y \;\Big|\; y \in \mathcal{Y}_{\text{tail}},\; \hat{y}_L(x) = y\Big)$$
   *Interpretation:* Out of all rare/tail samples that the full model **would have rescued**, what fraction did the shallow router kill prematurely?
3. **Aleatoric Compute Waste Ratio ($\text{ACWR}$):**
   $$\text{ACWR}(\tau) = P\Big(\hat{y}_{\ell_0}(x) \neq y \;\wedge\; \hat{y}_L(x) \neq y \;\Big|\; \ell^*(x) = L\Big)$$
   (Also reported explicitly as the **Full-Depth Escalation Rate on Corrupted / Reduced-Mucosal-View frames** where $f_L$ fails.)
4. **Recoverable Tail Escalation Recall ($\text{RTER}$):**
   $$\text{RTER}(\tau) = P\Big(\ell^*(x) = L \;\Big|\; y \in \mathcal{Y}_{\text{tail}},\; \hat{y}_{\ell_0}(x) \neq y,\; \hat{y}_L(x) = y\Big)$$
   *Interpretation:* When shallow layer $\ell_0$ misses a rare sample that depth $L$ will get right, how often does the router catch it and escalate?

### The 3 Publication-Grade Plots to Produce

```mermaid
flowchart LR
    D1["Fig 1: The Hidden Collapse Frontier"] --> P1["Left: Overall Acc vs FLOPs (looks flat/great)"]
    D1 --> P2["Right: Tail Recall & PTKR vs FLOPs (cliffs sharply; Marginal CRC fails tail!)"]
    D2["Fig 2: Calibration vs Depth Stratification"] --> P3["Exit-depth histograms + Reliability curves split by Head / Tail / Aleatoric Noise"]
    D3["Fig 3: The VoC Quadrant & Pareto Gain"] --> P4["ACWR (Aleatoric Waste) vs RTER (Recoverable Tail Caught): MSP vs Temp-MSP vs VoC Gate vs Oracle"]
```

- **Figure 1 (The Headline Plot for Your 2-Page Pitch):** Side-by-side Pareto curves sweeping $\tau$ on `CIFAR-100-LT` and `Kvasir-Capsule`.
  - *Left panel:* Overall Accuracy vs. Relative GFLOPs (all routers look deceptively strong, barely dipping below $f_L$).
  - *Right panel:* **Tail Recall & PTKR vs. Relative GFLOPs** with a vertical callout marking the exact **Marginal CRC ($\alpha = 0.02$)** operating point and a star marker for static **`ViT-Tiny`**. Visually exposes how marginal risk control hides catastrophic tail collapse—and shows the Prototype VoC Gate shifting the Pareto curve cleanly upward!
- **Figure 2 (Mechanistic Diagnosis):** Exit-depth distribution + confidence histograms across three subpopulations: **Head/Normal**, **Tail/Rare Pathology**, and **Aleatoric Blur / Reduced Mucosal View**. Directly proves *why* MSP/Temp-MSP fails: Tail samples exit early with overconfident Head predictions, while blurred/unrecoverable frames get pushed all the way to layer 12!
- **Figure 3 (The 4-Outcome Compute Audit):** Stacked bar breakdown at fixed compute budget ($\bar{C} = 0.50$) showing what fraction of escalated deep compute each router spends on:
  1. `Shallow Wrong -> Deep Right (Tail)` *(High-value recovery)*
  2. `Shallow Wrong -> Deep Right (Head)` *(Moderate-value recovery)*
  3. `Both Wrong` *(Pure aleatoric waste)*
  4. `Both Right / Overthinking` *(Redundant compute)*

---

## 5. Day-by-Day Execution Plan (Single GPU, ~10–15 GPU Hours)

### Clean Repo Layout (Ready to Share Publicly with Supervisors)
```text
shallow-router-paradox/
├── configs/                 # YAML configs for CIFAR-100-LT and Kvasir-Capsule
├── data/
│   ├── cifar_lt.py          # Exponential LT generator (rho=100) + CIFAR-100-C loader
│   └── kvasir_capsule.py    # Video-disjoint split builder from metadata.csv
├── models/
│   ├── multi_exit_vit.py    # timm ViT-Small + exit heads at blocks {3,6,9,12}
│   ├── multi_exit_convnext.py
│   └── voc_gate.py          # Lightweight counterfactual disagreement MLP gate
├── routing/
│   ├── scorers.py           # MSP, Entropy, TempScaling, VoC, Oracle
│   └── conformal.py         # Marginal CRC (Jazbec et al. 2024) threshold solver
├── scripts/
│   ├── train_backbone.py    # Standard CE & Logit-Adjusted training + exit regimes
│   ├── cache_logits.py      # Save (h_l, logits_l, y, subgroup) for Cal & Test
│   └── evaluate_routing.py  # Fast CPU sweep over all routers + metrics
└── notebooks/
    └── make_pitch_figures.ipynb  # Generates Fig 1, Fig 2, Fig 3 (vector PDF/PNG)
```

> [!TIP]
> **Engineering speed hack (`cache_logits.py`):** Once a backbone + exit heads are trained, run **one single forward pass** over `Cal` and `Test` to cache `[h_3, h_6, h_9, logits_3, logits_6, logits_9, logits_12, y, subgroup_tag]` to disk (`.pt` files). After that, evaluating MSP, Entropy, Temperature Scaling, Marginal CRC, Oracle, and training 20 ablations of the VoC MLP gate takes **under 30 seconds each**!

### 7-Day Sprint Schedule

| Day | Concrete Deliverable | Compute / Effort |
| :--- | :--- | :--- |
| **Day 1** | Set up repo + PyTorch/`timm` environment. Build `cifar_lt.py` ($\rho = 100$ + CIFAR-100-C blur/noise probe) and `kvasir_capsule.py` (inspect `metadata.csv`, verify zero video overlap across `Train`/`Cal`/`Test`). | CPU / ~3 hrs |
| **Day 2** | Train `vit_small_patch16_224` (Logit-Adjusted + standard CE) and static `vit_tiny_patch16_224` on CIFAR-100-LT. Verify full-depth $f_L$ achieves solid Tail recall (target $>35\text{--}45\%$ on $\rho=100$ Tail classes). Train Regime A (frozen) & Regime B (joint) exits. | ~2.5 GPU hrs |
| **Day 3** | Cache `Cal`/`Test` features & logits on CIFAR-100-LT+C. Implement MSP, Entropy, Temp-Scaled MSP, Marginal CRC ($\alpha \in \{0.01, 0.02, 0.05\}$), and Oracle. Run first diagnostic sweep to check **H1 & H2**! | ~0.5 GPU hrs |
| **Day 4** | Train `vit_small_patch16_224` (Logit-Adjusted / focal-weighted) + static `vit_tiny` + Regime A/B exits on **video-disjoint Kvasir-Capsule** (both Binary Triage + Multi-Class). Cache `Cal`/`Test` logits. | ~4 GPU hrs |
| **Day 5** | Run cross-architecture sanity check (`convnext_tiny` on CIFAR-100-LT) + evaluate all baseline routers on Kvasir-Capsule (explicitly auditing `Reduced mucosal view` vs. rare pathology). | ~3 GPU hrs |
| **Day 6** | Train **Prototype VoC Gate** (both unweighted disagreement and tail-weighted disagreement) on cached `Cal` embeddings for both datasets. Run ablations (input features: `[p_l, H]` vs. `[h_l, p_l, H]`) to test **H3**! | ~0.5 GPU hrs |
| **Day 7** | Generate clean vector **Figures 1–3** (colorblind-safe palette, 300 DPI + PDF), compute bootstrap 95% confidence intervals across test samples/videos, insert Figure 1 into your 2-page PDF pitch, and publish the clean repo README. | CPU / ~4 hrs |

---

## 6. Scientific Falsification & Decision Matrix

A real researcher defines **before running the code** what each outcome would mean. Every possible outcome below yields a sharp, actionable next step:

| Empirical Outcome After Day 6 | Scientific Interpretation | Immediate Research Action |
| :--- | :--- | :--- |
| **Outcome A (Full Confirmation):** H1, H2, and H3 all hold strongly on both CIFAR-100-LT+C and Kvasir-Capsule (PTKR spikes under Marginal CRC; VoC gate clearly beats Temp-MSP & static ViT-Tiny). | Textbook validation of WP1's core premise. | Embed **Figure 1** directly into the 2-page pitch and begin contacting target core-ML supervisors immediately. |
| **Outcome B (Regime-Specific Collapse):** H1 is severe under Regime A (frozen backbone), but largely disappears under Regime B (joint training)—*at the cost of dropping full-depth $f_L$ accuracy*. | Discovers a **Gradient-Interference vs. Tail-Safety Trade-off** in multi-exit optimization (shallow tail supervision hurts deep capacity!). | Sharpen WP1 around **gradient-conflict-free multi-exit architectures** (e.g., decoupled stop-gradient adapters or Mixture-of-Depths routing). |
| **Outcome C (Representation Blindness):** H1 & H2 hold strongly, **but the Prototype VoC Gate fails to beat Temp-Scaled MSP** even when given full $h_\ell(x)$. | **Even deeper architectural finding:** shallow layers $h_\ell$ *irreversibly discard* the high-frequency/anomaly geometry needed for *any* shallow router to detect tail risk! | Pivot WP1 from *router objective design* to **trunk architecture design** (e.g., lightweight residual anomaly-preserving bypasses or multi-scale feature taps feeding the routing gate). |
| **Outcome D (Static Floor Dominates):** Static `vit_tiny` matches or dominates *all* layer-exit routers (even Oracle!) on the Compute vs. Tail-Recall frontier. | Genuine falsification of frame-level early exiting on that task—showing uniform spatial processing is the wrong axis of adaptivity. | Pivot immediately to **token/patch-level conditional computation (Mixture-of-Depths)** or **temporal streaming memory promotion (WP2: SSM + sparse attention)**, where adaptivity acts across space/time rather than whole-image depth. |
