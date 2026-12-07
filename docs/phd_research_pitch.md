# PhD Research Pitch: Risk-Controlled Asymmetric Routing & Cascades for Non-Stationary Streams

**Applicant:** Kasim Emre Sahin (MSc in Engineering – Software Engineering, University of Southern Denmark, 2025)  
**Target Research Area:** Conditional Computation, Adaptive Inference (Cascades, Early Exits & Token Routing), Distribution-Free Risk Control  
**Target Venues:** ICLR, ICML, NeurIPS

---

## 1. Motivation: Adaptive Inference Breaks Under Asymmetric Risk & Shift

Modern deep learning systems increasingly replace static inference with **conditional computation**—routing "easy" inputs through cheap pathways (two-stage model cascades, Early-Exit Neural Networks, or token-level Mixture-of-Depths; Raposo et al., 2024; Schuster et al., 2022) and reserving heavy computation for ambiguous inputs.

When deployed outside balanced, IID benchmarks—such as continuous clinical video, physiological telemetry, or long-tailed perception—adaptive routing confronts a core structural tension we term the **Shallow-Router Paradox**:

> **Core Thesis:** *Delegating compute-saving decisions to cheap shallow representations or small screening models places the weakest, worst-calibrated predictor in control of whether rare, subtle, or shifted events ever receive deep computation. Under realistic long-tail prevalence and unseen corruptions, standard confidence routing and marginal risk bounds either fail to save meaningful compute or silently violate rare-class recall while escalating irreducible aleatoric noise.*

---

## 2. Positioning Against the 2023–2026 Literature

Recent work has laid rigorous foundations for deferral and conformal early exiting, yet three tightly connected questions remain open:

1. **Counterfactual Deferral Under Asymmetric Rare-Class Costs & Unseen Corruptions.**  
   Jitkrittum et al. (*When Does Confidence-Based Cascade Deferral Suffice?*, NeurIPS 2023) formally characterized why confidence-based deferral fails under label/aleatoric noise, distribution shift, and specialist downstream models, and Kubaty et al. (*Rethinking Calibration for Early-Exit Neural Networks*, ICML 2026) showed that calibrating intermediate heads does not optimize early-exit routing (proposing Early-Exit Failure Prediction, EEFP). Earlier work (*ELF*, Duggal et al., 2020) also linked early exits to long-tail hardness. However, **systematic comparison across adaptive mechanisms (shared-trunk early exits vs. decoupled two-stage cascades vs. token-level routing)** under **asymmetric tail loss** $\mathcal{L}_{\text{asym}}$ and **held-out unseen corruptions** remains underexplored. Formally, an asymmetric counterfactual router should estimate marginal utility of escalation:
   $$\Delta U_\ell(x) = \mathbb{E}\big[\mathcal{L}_{\text{asym}}(f_\ell(x), y) - \mathcal{L}_{\text{asym}}(f_L(x), y) \;\big|\; h_\ell(x)\big]$$
   rather than relying on scalar entropy or in-distribution calibration alone.

2. **Stateless Frame Routing vs. Stateful Episode-Aware Deferral.**  
   Most adaptive inference and conformal routing methods (including recent LLM/reasoning routers such as CP-Router) treat inputs as stateless IID frames. In continuous streams ($10^4\text{--}10^5$ frames), consecutive observations are strongly autocorrelated and often 90%+ redundant. Rather than competing with frontier labs to invent new foundation backbones, a lightweight **stateful/recurrent routing policy** can exploit temporal redundancy and cross-frame evidence to decide *when* to invoke a frozen heavy backbone or vision-language model.

3. **Cluster-Conditional & Shift-Aware Selection-Safe Risk Control (Confronting Small-$M$ Limits).**  
   Jazbec et al. (*Fast yet Safe*, NeurIPS 2024) brought Conformal Risk Control (Angelopoulos et al., ICLR 2024) to IID early exits, and Habib & Shihab (*Selection-Safe Conformal Early Exit*, 2026) plus Xu et al. (*Selective Conformal Risk Control*, 2025/2026) resolved post-selection coverage loss under adaptive depth. Parallel 2024–2026 work (*Hierarchical Group-Conditional CRC*, *Generalized Hierarchical Conformal Prediction*) addresses subgroup and clustered observations. Yet two hard boundaries persist in real deployments: (i) **marginal** bounds mask tail collapse under extreme prevalence skew, and (ii) when calibration contains only $M$ independent episodes/patients (e.g., $M \approx 5\text{--}10$ in small clinical cohorts), cluster-exchangeable conformal resolution is bounded below by $1/(M+1)$, and unbounded cross-episode shift invalidates guarantees without **explicit shift detection and safe full-depth fallback/abstention**.

---

## 3. Diagnostic Pre-Study Protocol (Leak-Free Suite in `shallow-router-paradox`)

To ground this PhD agenda empirically before enrollment, I built a reproducible diagnostic suite (`shallow-router-paradox`) specifically engineered to avoid common early-exit evaluation pitfalls:

- **Strict 5-Way Disjoint Splits (`Train / Val / Cal_Fit / Cal_CRC / Test`):** Checkpoint selection uses `Val` only (balanced accuracy across exits after warmup); temperature scaling $T_\ell$ and Value-of-Compute (VoC) routers fit strictly on clean `Cal_Fit`; Marginal CRC calibrates strictly on untouched clean `Cal_CRC` (preserving exact split-conformal exchangeability for `MSP`, `Temp-MSP`, `VoC`, and `Cascade`).
- **Two-Stage Cascade & Static Floor Controls:** Evaluates shared-trunk `ViT-Small` (Frozen 35-epoch linear probes & converged Joint training) and `ConvNeXt-Tiny` directly against **Static `ViT-Tiny` (`0.27` FLOPs)** and a **Two-Stage Cascade (`ViT-Tiny → ViT-Small`, `0.27 → 1.27` FLOPs)**—addressing the central 2026 critique that decoupled cascades often dominate single-trunk early exits.
- **Unseen Corruptions & Self-Supervised VoC Ablations:** On `CIFAR-100-LT` ($\rho = 100$), VoC routers train strictly on clean `Cal_Fit` (testing self-supervised disagreement $\mathbb{I}[\hat{y}_\ell \neq \hat{y}_L]$, tail-weighted disagreement, probability-only `[p_l, H]` ablation, and supervised rescue) and are stress-tested on **held-out unseen severity-5 corruptions** (`defocus_blur`, `frost`/`pixelate`, `motion_blur`/`fog`), evaluated under **both** balanced test and **long-tail prevalence (`Tail ~3.4%`)**, alongside a **video-disjoint `Kvasir-Capsule`** clinical endoscopy benchmark (`cluster_crc_resolution_floor` logged explicitly).

> **[PRE-STUDY RE-RUN STATUS — DO NOT SEND UNTIL POPULATED]:** *Initial exploratory runs revealed three critical methodological insights that motivated the v2 leak-free suite above: (1) static `ViT-Tiny` dominates frozen-trunk early exits on fine-grained `CIFAR-100-LT`, underscoring the need for cascade and joint-training comparisons; (2) converged Epoch-15 joint supervision substantially improves shallow tail recall over frozen probes; and (3) small-cohort patient-disjoint video (`Kvasir-Capsule`, $43$ videos with $1\text{--}3$ videos per rare subtype) exhibits severe cross-patient router shift and hits the $1/(M+1)$ cluster-conformal floor. Populate this section with the verified 3-seed v2 results table (`CIFAR-100-LT` balanced + LT prevalence, CE vs. Logit-Adjusted, Cascade vs. Early Exit, and unseen-corruption ACWR) after running `notebooks/colab_runner.ipynb` v2.*

---

## 4. Proposed 3-Year PhD Agenda (Cohesive 3-Paper Spine)

Rather than spanning unrelated subfields, this PhD focuses cleanly on **asymmetric, risk-controlled adaptive routing across static and streaming regimes**:

- **Paper 1 (Year 1 — Mechanisms & Asymmetric Deferral):** *Asymmetric Counterfactual Deferral Across Adaptive Inference Paradigms.*  
  Systematically compare **Early Exits vs. Two-Stage Cascades vs. Token-Level Mixture-of-Depths** under realistic long-tail prevalence, asymmetric tail miss costs, and unseen aleatoric corruptions. Formalize when shared-trunk depth-delayed tail emergence hurts early exits relative to cascades, and design self-supervised asymmetric counterfactual deferral rules building directly on Jitkrittum et al. (2023) and Kubaty et al. (2026).  
  *Benchmarks:* `CIFAR-100-LT`, `ImageNet-LT` + held-out `ImageNet-C` corruptions, multi-seed ablations.

- **Paper 2 (Year 2 — Stateful Temporal Routing):** *Stateful Episode-Aware Routing for Redundant Continuous Streams.*  
  Design a lightweight **stateful/recurrent routing policy** (operating over frozen pretrained vision or multimodal backbones—avoiding costly foundation pretraining) that leverages temporal continuity and epistemic surprise to decide when a redundant frame/step can be skipped vs. escalated to a heavy model or multi-frame attention window.  
  *Benchmarks:* Multi-episode streams with **$\ge 100$ independent episodes/patients** (e.g., `MIMIC-IV`, `SUN-SEG` / polyp video sequences, `PhysioNet`, or long egocentric/surveillance video) where temporal redundancy makes conditional compute clearly superior to static downscaling.

- **Paper 3 (Year 2.5–3 — Certifiable Risk Under Shift & Systems Deployment):** *Cluster- & Tail-Conditional Selection-Safe Risk Control with Shift Abstention.*  
  Extend Selection-Safe Conformal Risk Control to hierarchical/clustered episodes and class-conditional tail budgets ($\mathbb{E}[\text{FNR}_{\text{tail}}] \le \alpha$), confronting finite-cluster $1/(M+1)$ limits via hierarchical pooling and adding **online shift-detection monitors that safely abstain / escalate to full depth** when exchangeability breaks. Validate true wall-clock latency, tail latency (p99), and energy on **batch-size-1 streaming inference** (Embedded Linux edge node + cloud escalation).

---

## 5. Background & Research Readiness

- **Rare-Event Clinical Vision (BSc Thesis, Grade 12/A; IEEE IPAS 2022):** Co-authored *"A CNN Architecture for Detection and Segmentation of Colorectal Polyps from CCE Images"* with Odense University Hospital and SDU on wireless capsule endoscopy.
- **High-Stakes Longitudinal ML (MSc Thesis, 40 ECTS, Grade 10/B):** Modeled major osteoporotic fracture risk merging Danish National Health Registries and DXA scans inside Statistics Denmark's regulated environment (Keras, Decision Trees, SHAP).
- **Systems & Trustworthy Engineering Foundation:** Top grades in **Big Data & Real-Time Streaming** (12/A; Kafka, PySpark), **Trustworthy Systems** (12/A), **IoT** (10/B), **Industrial CPS** (10/B), **Model-Driven Software Development** (10/B), and **Calculus & Linear Algebra** (10/B), alongside Embedded Linux and Cloud Computing Continuum coursework.

---

### Selected References
- Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., & Schuster, T. (2024). *Conformal Risk Control.* ICLR 2024.
- Duggal, R., Freitas, S., Dhamnani, S., Chau, D. H., & Sun, J. (2020). *ELF: An Early-Exiting Framework for Long-Tailed Classification.* arXiv:2006.11979.
- Habib, A. B., & Shihab, I. F. (2026). *Selection-Safe Conformal Early Exit: Distribution-Free Coverage under Adaptive Depth.* arXiv/OpenReview.
- Jazbec, M., Timans, A., Veljković, T. H., Sakmann, K., Zhang, D., Naesseth, C. A., & Nalisnick, E. (2024). *Fast yet Safe: Early-Exiting with Risk Control.* NeurIPS 2024.
- Jitkrittum, W., Gupta, N., Menon, A. K., Narasimhan, H., Rawat, A. S., & Kumar, S. (2023). *When Does Confidence-Based Cascade Deferral Suffice?* NeurIPS 2023.
- Kubaty, P., Szatkowski, F., Choczyński, G., Nalisnick, E., & Wójcik, B. (2026). *Rethinking Calibration for Early-Exit Neural Networks.* ICML 2026.
- Menon, A. K., Jayasumana, S., Rawat, A. S., Jain, H., Veit, A., & Kumar, S. (2021). *Long-Tail Learning via Logit Adjustment.* ICLR 2021.
- Raposo, D., Ritter, S., Richards, B., Lillicrap, T., Humphreys, P. C., & Santoro, A. (2024). *Mixture-of-Depths.* arXiv:2404.02258.
- Schuster, T., et al. (2022). *Confident Adaptive Language Modeling.* NeurIPS 2022.
- Smedsrud, P. H., et al. (2021). *Kvasir-Capsule, a video capsule endoscopy dataset.* Scientific Data.
- Tashk, A., Sahin, K. E., Herp, J., & Nadimi, E. S. (2022/2023). *A CNN Architecture for Detection and Segmentation of Colorectal Polyps from CCE Images.* IEEE IPAS.
- Xu, Y., Guo, W., & Wei, Z. (2025/2026). *Selective Conformal Risk Control.* arXiv:2512.12844.
