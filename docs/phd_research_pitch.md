# PhD Research Pitch: Risk-Controlled Conditional Computation for Rare-Event Continuous Streams

**Applicant:** Kasim Emre Sahin (MSc in Engineering – Software Engineering, University of Southern Denmark, 2025)  
**Target Research Area:** Deep Learning Architecture Design, Conditional Computation, Long-Horizon Sequence Modeling, Distribution-Free Risk Control  
**Target Venues:** ICLR, ICML, NeurIPS

---

## 1. Motivation: The Core Tension in Modern Neural Architecture Design

Modern deep learning architectures remain largely **computationally static**: a Vision Transformer, ConvNeXt, or hybrid sequence model allocates uniform depth, attention, and memory to every input, regardless of whether that input is trivial background or an ambiguous, high-stakes anomaly. In response, **conditional computation**—including Early-Exit Neural Networks (EENNs), Mixture-of-Depths (Raposo et al., 2024), Confident Adaptive Language Modeling (Schuster et al., 2022), and sub-quadratic State-Space Models (SSMs)—has emerged as a central paradigm for scaling inference efficiency.

However, deploying input-adaptive architectures outside clean, class-balanced IID benchmarks exposes a **fundamental architectural failure mode** that current theory and routing mechanisms overlook: **the Shallow-Router Paradox**.

> **Core Thesis Statement:** *When an architecture delegates compute-saving decisions to shallow layers or fixed-size recurrent states, the exact component with the weakest semantic abstraction and poorest tail calibration controls whether rare, subtle, or shifted signals are ever processed deeply. Consequently, naive adaptive architectures achieve impressive average FLOP reductions while silently collapsing recall on long-tailed, rare, or out-of-distribution events.*

---

## 2. Three Open Structural Gaps in the 2024–2026 Literature

Recent core ML work has made major strides on safe early exiting and sub-quadratic sequence modeling, yet three tightly coupled gaps remain unresolved:

1. **Marginal Risk Bounds Mask Class-Conditional Tail Collapse.**  
   Jazbec et al. (*Fast yet Safe: Early-Exiting with Risk Control*, NeurIPS 2024) established finite-sample risk control for early-exit thresholds on IID inputs, and recent extensions (*Selection-Safe Conformal Early Exit*, Habib & Shihab, 2026; *Selective Conformal Risk Control*, Xu et al., 2025/2026) address coverage breaks induced by data-dependent exit selection. Yet **marginal** risk bounds ($\mathbb{E}[\text{error}] \le \alpha$) are trivially satisfied under heavy class imbalance (e.g., $1\text{:100}$ to $1\text{:1,000}$) even when shallow exits misclassify **nearly 100% of rare-class instances** onto the majority manifold.

2. **Confidence Calibration $\neq$ Counterfactual Value of Computation.**  
   Kubaty et al. (*Rethinking Calibration for Early-Exit Neural Networks*, ICML 2026) demonstrated that calibrated intermediate probabilities are neither necessary nor sufficient for optimal early-exit routing, motivating failure-prediction objectives (EEFP). A deeper distinction remains unmodeled at the architectural level: shallow uncertainty arises from both **irreducible aleatoric ambiguity** (blur, sensor dropout—where deeper layers also fail, so escalating wastes compute) and **depth-recoverable epistemic insufficiency** (subtle semantic/contextual signals where deeper layers flip the prediction). Routers must estimate the *counterfactual marginal utility of additional computation*:
   $$\Delta U_\ell(x) = \mathbb{E}\big[\mathcal{L}_{\text{asym}}(f_\ell(x), y) - \mathcal{L}_{\text{asym}}(f_L(x), y) \;\big|\; h_\ell(x)\big]$$
   under asymmetric tail loss $\mathcal{L}_{\text{asym}}$, rather than raw prediction entropy.

3. **Stateless IID Exits vs. Stateful Hybrid Memory in Long Non-Stationary Streams.**  
   Nearly all risk-controlled early-exit methods assume **stateless, IID single inputs**. In long continuous streams ($10^4\text{--}10^5$ steps—e.g., video streams, sensor telemetry, longitudinal event sequences), adaptive computation is inherently **stateful**. Pure linear-time SSMs offer $\mathcal{O}(1)$ inference memory but suffer from proven **recency bias, over-smoothing, and associative-recall bottlenecks** (Wang et al., ICLR 2025), silently overwriting rare past events. Full self-attention preserves episodic recall at prohibitive $\mathcal{O}(L^2)$ cost. How to dynamically trigger **exact episodic memory promotion** from an $\mathcal{O}(1)$ recurrent backbone—while maintaining distribution-free risk control under **temporal autocorrelation**—remains open.

---

## 3. Proposed PhD Research Agenda (3-Paper Core ML Arc)

This PhD investigates **architectural co-design of routing, hybrid state memory, and statistical risk control** across three connected milestones:

- **WP1 (Year 1) — Formalizing & Mitigating Tail-Risk Collapse in Dynamic-Depth Architectures.**  
  *Question:* Under long-tailed distributions and distribution shift, what structural properties cause shallow exits and Mixture-of-Depths routers to suppress depth-recoverable tail signals, and how do we learn counterfactual **Value-of-Compute (VoC)** routing gates that separate aleatoric waste from recoverable tail errors?  
  *Method & Evaluation:* Formalize **Premature Tail-Kill Rate (PTKR)**—the rate at which inputs correctly classified by the full network are terminated incorrectly at shallow depth. Design lightweight disagreement-distilled VoC routing heads and test across **CIFAR-100-LT / ImageNet-LT + Corruptions (CIFAR-C / ImageNet-C)** alongside a real-world extreme-imbalance visual stream (**Kvasir-Capsule**, patient-disjoint splits). Compare rigorously against distilled static models, decoupled two-stage cascades, calibrated MSP, and marginal risk control.

- **WP2 (Year 2) — Event-Triggered Hybrid SSM–Attention Architectures for Rare-Event Streams.**  
  *Question:* Can a stateful streaming backbone running an $\mathcal{O}(1)$ SSM dynamically promote only high-VoC / high-surprise tokens into a bounded episodic key–value buffer for sparse cross-step attention—eliminating the SSM associative-recall bottleneck without quadratic scaling?  
  *Method & Evaluation:* Co-design selective state-compression and surprise-gated KV eviction/promotion rules. Evaluate on controlled synthetic **long-horizon rare-needle streaming recall benchmarks** ($10^4+$ steps), physiological/event time-series streams (**MIMIC-IV**), and full-length sequential video streams (**Kvasir-Capsule / SUN-SEG**).

- **WP3 (Year 2.5–3) — Selection-Safe, Class-Conditional Risk Control under Temporal Correlation & Hardware Split Constraints.**  
  *Question:* How can routing boundaries in stateful adaptive architectures be calibrated jointly with the network to guarantee finite-sample, tail-sensitive risk bounds ($\mathbb{E}[\text{FNR}_{\text{tail}}] \le \alpha$) under both data-dependent path selection and non-IID stream autocorrelation?  
  *Method & Evaluation:* Extend Selection-Safe Conformal Risk Control (Angelopoulos et al., ICLR 2024; Habib & Shihab, 2026) using **episode/cluster-level exchangeability** and **online adaptive conformal weighting** for non-stationary streams. Validate real wall-clock latency, energy, and bandwidth trade-offs on **batch-size-1 streaming inference** (Embedded Linux edge node + cloud escalation), where conditional compute avoids batched-GPU jaggedness and delivers true end-to-end systems speedups.

---

## 4. Background & Research Readiness

My motivation for this problem comes directly from building real systems where these exact structural assumptions break:
- **Rare-Event Vision Architectures (BSc Thesis, Grade 12/A; IEEE IPAS 2022):** Co-authored *"A CNN Architecture for Detection and Segmentation of Colorectal Polyps from CCE Images"* with Odense University Hospital and SDU—systematically benchmarking vision architectures on Colon Capsule Endoscopy, where >99% of ~50,000 frames are uninformative mucosa and rare flat lesions carry severe miss costs.
- **High-Stakes Longitudinal ML (MSc Thesis, 40 ECTS, Grade 10/B):** Modeled major osteoporotic fracture risk using Danish National Health Registries and DXA bone scans in a strict security environment at Statistics Denmark, confronting severe class imbalance, costly selective screening, and post-hoc explanation limits (SHAP).
- **Systems & Trustworthy Engineering Foundation:** Top marks in **Big Data & Real-Time Streaming** (12/A; Kafka, PySpark), **Trustworthy Systems** (12/A), **IoT** (10/B), **Industrial CPS** (10/B), **Model-Driven Software Development** (10/B), and **Calculus & Linear Algebra** (10/B), alongside Embedded Linux and Cloud Computing Continuum coursework.

**Immediate Next Step (Pre-Enrollment Validation):** I have designed a 1-week single-GPU diagnostic study on CIFAR-100-LT + CIFAR-100-C and patient-disjoint Kvasir-Capsule to empirically quantify Premature Tail-Kill Rate (PTKR) and verify whether a counterfactual Value-of-Compute gate outperforms calibrated MSP and marginal risk control before scaling into WP1.

---

### Selected References
- Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., & Schuster, T. (2024). *Conformal Risk Control.* ICLR 2024.
- Habib, A. B., & Shihab, I. F. (2026). *Selection-Safe Conformal Early Exit: Distribution-Free Coverage under Adaptive Depth.* arXiv/OpenReview.
- Jazbec, M., Timans, A., Veljković, T. H., Sakmann, K., Zhang, D., Naesseth, C. A., & Nalisnick, E. (2024). *Fast yet Safe: Early-Exiting with Risk Control.* NeurIPS 2024.
- Kubaty, P., Szatkowski, F., Choczyński, G., Nalisnick, E., & Wójcik, B. (2026). *Rethinking Calibration for Early-Exit Neural Networks.* ICML 2026.
- Raposo, D., Ritter, S., Richards, B., Lillicrap, T., Humphreys, P. C., & Santoro, A. (2024). *Mixture-of-Depths: Dynamically allocating compute in transformer-based language models.* arXiv:2404.02258.
- Schuster, T., Fisch, A., Gupta, J., Dehghani, M., Bahri, D., Tran, V., Tay, Y., & Metzler, D. (2022). *Confident Adaptive Language Modeling.* NeurIPS 2022.
- Tashk, A., Sahin, K. E., Herp, J., & Nadimi, E. S. (2022/2023). *A CNN Architecture for Detection and Segmentation of Colorectal Polyps from CCE Images.* IEEE IPAS.
- Wang, P., Cai, R., Wang, Y., Zhu, J., Srivastava, P., Wang, Z., & Li, P. (2025). *Understanding and Mitigating Bottlenecks of State Space Models through the Lens of Recency and Over-smoothing.* ICLR 2025.
- Xu, Y., Guo, W., & Wei, Z. (2025/2026). *Selective Conformal Risk Control.* arXiv:2512.12844.
