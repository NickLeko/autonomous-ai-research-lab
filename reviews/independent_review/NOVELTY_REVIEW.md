> **Historical AI review, 11 December 2026.** References to missing licenses, attribution gaps and private files describe the reviewed snapshot. [Current provenance](../../CONTRIBUTIONS.md) · [MIT scope and exclusions](../../docs/rights.md) · [Corrections](../../docs/verification-report.md)

# Literature and novelty review

**Verification status.** Every entry marked ✔ was located during this review: its title, authors, venue and core claim were confirmed via web search, and where noted by reading the abstract or HTML. Details marked "(summary)" come from an automated page summary, not verbatim text. Entries marked ○ are well-known references that I cited from memory with stable identifiers but did not re-fetch here. Verify them before citing.

## 1. What the native study claims as its contribution

Astra's own statement in report.html §07 reads: *"a reproducible case with identical native responses, opposite signed effects from a fixed correction rule, a precommitted replication, a concrete class-balance boundary and a failed prospective prediction on that very case."*

To its credit, Astra already concedes that "the broad effect is established territory". The question is whether anything beyond the case study is new.

## 2. Closely related work

### A. Label bias and score-level calibration

**✔ Zhao, Wallace, Feng, Klein & Singh (2021). *Calibrate Before Use: Improving Few-Shot Performance of Language Models*. ICML. [arXiv 2102.09690](https://arxiv.org/abs/2102.09690) · [PMLR](https://proceedings.mlr.press/v139/zhao21c.html)**
- *Established:* LM label scores carry majority, recency and common-token biases. Re-centring on a content-free input raises accuracy by up to 30 points.
- *Relation:* Astra's mean-centring is the same family of method. Astra estimates the bias from a balanced unlabelled calibration set rather than from "N/A".
- *Status:* Prior art for the correction. Astra adds nothing here.

**✔ Zhou et al. (2024). *Batch Calibration: Rethinking Calibration for In-Context Learning and Prompt Engineering*. ICLR. [arXiv 2309.17249](https://arxiv.org/abs/2309.17249)**
- *Established:* Subtracting the mean class score over a batch unifies earlier calibrators. The authors also analyse where earlier calibrators fail.
- *Relation:* For binary log-odds, Astra's rule is batch calibration applied inductively from a separate balanced split.
- *Status:* Astra's correction is a known method.

**✔ Fei, Hou, Chen & Bosselut (2023). *Mitigating Label Biases for In-context Learning*. ACL. [arXiv 2305.19148](https://arxiv.org/abs/2305.19148) · [ACL](https://aclanthology.org/2023.acl-long.783)**
- *Established:* Domain-label bias. Domain words alone shift label preferences, and content-free calibration misses this.
- *Relation:* Closely related to my valence-leakage finding. Domain and sentiment content move the label score regardless of the query.
- *Status:* Conceptual precedent.

**✔ Reif & Schwartz (2024). *Beyond Performance: Quantifying and Mitigating Label Bias in LLMs*. NAACL. [ACL](https://aclanthology.org/2024.naacl-long.378) · [arXiv 2405.02743](https://arxiv.org/abs/2405.02743)**
- *Established:* Label bias measured across 279 tasks and ten LLMs. Accuracy alone hides bias, and bias persists after debiasing.
- *Status:* Prior art for the point that "accuracy hides score structure".

**✔ Guo & Yuan (2026). *Label Collapse in Diffusion Language Model In-Context Learning*. NeurIPS 2026 DiffuLM workshop. [arXiv 2610.16839](https://arxiv.org/abs/2610.16839)**
- *Established:*
  - "Label collapse" is defined as query-independent label output.
  - "Separation" is the logit gap between the two label tokens. It is proposed as a diagnostic that reveals collapse hidden by surface accuracy.
  - Five 8–9B models (diffusion and autoregressive) on SST-2 and XSTest.
  - Batch calibration restored balance in 45 of 45 collapsed conditions but accuracy in only 36. Contextual calibration repaired 16 of 45.
  - (Summary) Contextual calibration and PMI broke some healthy conditions.
- *Relation:* This is the closest precedent. It covers the same diagnostic: the label-token logit gap behind constant surface answers. It covers the same task, SST-2, and the same distinction between restoring balance and restoring accuracy. As far as I could tell, it reports no AUC or inverted-orientation analysis.
- *Status:* Astra's "identical answers conceal different rankings" is a small-model replication and extension of this diagnostic. It is not a new idea.

**✔ Bhatt & Ivanova (2025). *Estimating and Correcting Yes-No Bias in Language Models*. CogSci. [eScholarship](https://escholarship.org/uc/item/2c04k26b)**
**✔ Bhatt & Ivanova (2026). *RBCorr: Response Bias Correction in Language Models*. [arXiv 2602.12445](https://arxiv.org/abs/2602.12445)**
- *Established:* Yes/no response bias varies widely across 16 open models. A LogProbs-based correction helps. (Summary) That correction depends heavily on the model, the dataset and the prompt format.
- *Status:* Prior art for both the all-Yes bias and the prompt-dependence of yes/no bias correction.

**✔ Dentella, Günther & Leivada (2023). *Systematic testing of three Language Models reveals low language accuracy, absence of response stability, and a yes-response bias*. PNAS 120(51). [PDF](https://ddd.uab.cat/pub/artpub/2023/287647/pnas_a2023v120n51art2309583120.pdf)**
- *Established:* A yes-response bias in all of the LMs tested.
- *Status:* Prior art for the yes-bias component.

### B. Shift versus orientation of the decision boundary

**✔ Gundem, Dong, Zhang, Tarokh & Qi (2025/2026). *Boosting In-Context Learning in LLMs Through the Lens of Classical Supervised Learning*. [arXiv 2505.23783](https://arxiv.org/abs/2505.23783)**
- *Established:* Their abstract states that many calibration methods are "equivalent to merely shifting the LLM's decision boundary without having the ability to alter its orientation". This "proves inadequate when biases cause the LLM to be severely misaligned." They propose Supervised Calibration, which learns an affine transform including sign/scale from k = 4–16 in-context labels.
- *Relation:* This is **the conceptual core of Astra's "opposite calibration effects"**. A shift cannot fix an inverted ranking. My C7 shows the same: 8 labels recover 73% where mean-centring gives 24%.
- *Status:* Astra's finding is a concrete instance of an already-stated limitation.

**✔ Opitz (2024). *Schroedinger's Threshold: When the AUC Doesn't Predict Accuracy*. LREC-COLING. [ACL](https://aclanthology.org/2024.lrec-main.1255/)**
- *Established:* AUC and thresholded accuracy can diverge sharply.
- *Status:* Prior art for discrimination versus decision performance.

**Discrimination versus calibration** is classic statistics (ROC analysis). That ranking survives a monotone shift is an identity, not a finding. Astra's own reviewers already said so.

### C. Negation, question inversion and prompt understanding

**✔ Kassner & Schütze (2020). *Negated and Misprimed Probes for Pretrained Language Models*. ACL. [ACL](https://aclanthology.org/2020.acl-main.698) · [arXiv 1911.03343](https://arxiv.org/abs/1911.03343)**
- *Established:* PLMs largely fail to distinguish negated from non-negated cloze probes.
- *Status:* Prior art for question-polarity insensitivity.

**✔ Jang, Ye & Seo (2023). *Can Large Language Models Truly Understand Prompts? A Case Study with Negated Prompts*. TL4NLP / PMLR 203. [arXiv 2209.12711](https://arxiv.org/abs/2209.12711)**
- *Established:* Across 9 tasks, OPT, GPT-3 and InstructGPT models often act on a negated instruction as if it were the original. The paper reports inverse scaling with size.
- *Status:* Strong prior art. The core behavioural finding, that a model answers the inverted question as if it were the original, is already documented.

**✔ García-Ferrero et al. (2023). *This is not a Dataset: A Large Negation Benchmark to Challenge LLMs*. EMNLP. [ACL](https://aclanthology.org/2023.emnlp-main.531)**
- *Established:* LLMs rely on surface cues rather than understanding negation.
- *Status:* Prior art.

### D. Answer order, prompt format and first-token evaluation

**✔ Zheng et al. (2024). *Large Language Models Are Not Robust Multiple Choice Selectors* (PriDe). ICLR. [arXiv 2309.03882](https://arxiv.org/abs/2309.03882)**
- *Established:* Option-ID token bias drives order sensitivity. A label-free permutation prior helps.
- *Relation:* Astra's most striking secondary result is SmolLM2 news under "No or Yes" ordering (AUC .94 → .40). That is a strong order effect, but it belongs to a known class.

**✔ Sclar, Choi, Tsvetkov & Suhr (2024). *Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design*. ICLR. [arXiv 2310.11324](https://arxiv.org/abs/2310.11324)**
- *Established:* Formatting changes alone move accuracy by up to 76 points. The authors recommend reporting a spread across plausible formats.
- *Relation:* My paraphrase results (Qwen's sign changes with the wording) are exactly this concern. Astra used one wording per polarity.

**✔ Wang et al. (2024). *"My Answer is C": First-Token Probabilities Do Not Match Text Answers in Instruction-Tuned Language Models*. Findings of ACL. [arXiv 2402.14499](https://arxiv.org/abs/2402.14499)** · follow-up [arXiv 2404.08382](https://arxiv.org/abs/2404.08382)
- *Relation:* Astra correctly audited unrestricted top tokens and 4-token greedy prefixes. That is good practice, and nothing in it is new.

**✔ Pecher, Spiegel, Belanec & Cegin (2026). *Revisiting Prompt Sensitivity in LLMs for Text Classification: The Role of Prompt Underspecification*. [arXiv 2602.04297](https://arxiv.org/abs/2602.04297)**
- Prompt underspecification inflates sensitivity. Astra's prompts are explicit, so this is a weak alternative explanation here.

**✔ Holtzman et al. (2021). *Surface Form Competition*. EMNLP. [ACL](https://aclanthology.org/2021.emnlp-main.564)**
- PMI-style scoring relative to a domain premise. This is a natural alternative to mean-centring and was not compared.

### E. Unsupervised performance estimation and sign ambiguity

**✔ Fu, Ye, Xu, Ren & Jia (2023). *Estimating Large Language Model Capabilities without Labeled Test Data*. Findings of EMNLP. [arXiv 2305.14802](https://arxiv.org/abs/2305.14802)**
- A meta-model on confidence features predicts ICL accuracy. It matches 40 labelled examples in 8 of 12 settings.
- *Relation:* Astra's vote-based forecast is a simpler, unfitted variant and failed out of distribution.

**✔ Baek, Jiang, Raghunathan & Kolter (2022). *Agreement-on-the-Line*. NeurIPS. [arXiv 2206.13089](https://arxiv.org/abs/2206.13089)**
- Label-free OOD accuracy estimation from model agreement. Astra's "other-prompt votes" proxy is agreement-based in the same spirit.

**✔ Burns, Ye, Klein & Steinhardt (2023). *Discovering Latent Knowledge in Language Models Without Supervision* (CCS). ICLR. [arXiv 2212.03827](https://arxiv.org/abs/2212.03827)**
- The CCS objective is symmetric under flipping the probe. In general, unsupervised truth directions are identified only up to sign. My reading is that the sign needs labels or an anchor; I did not verify the paper's exact handling.
- *Relation:* Astra's "complementing the labels reverses the gain, so unconditional identification is impossible" is this well-known symmetry. The 19.06-point "impossibility bound" is a triangle inequality on identical inputs. It is correct, but trivial.

### F. Earlier counting and RoPE studies

- **✔ Kazemnejad et al. (2023). *The Impact of Positional Encoding on Length Generalization in Transformers*. NeurIPS. [arXiv 2305.19466](https://arxiv.org/abs/2305.19466)** RoPE and other PEs generalize poorly in length on reasoning tasks, and NoPE does better. This makes the counting study's result plausible a priori: features read before rotation transfer to longer lists better than features read after it.
- **✔ Yehudai et al. (2024/2026). *When Can Transformers Count to n?* UAI. [arXiv 2407.15160](https://arxiv.org/abs/2407.15160)** Query-counting task. Astra cites it.
- ○ Su et al. (2021). *RoFormer* [arXiv 2104.09864](https://arxiv.org/abs/2104.09864). ○ Chen et al. (2023). *Extending Context Window … via Positional Interpolation* [arXiv 2306.15595](https://arxiv.org/abs/2306.15595), the precedent for the "interpolate distances" repair. ○ Hewitt & Liang (2019). *Designing and Interpreting Probes with Control Tasks* [arXiv 1909.03368](https://arxiv.org/abs/1909.03368). ○ D'Amour et al. (2020). *Underspecification* [arXiv 2011.03395](https://arxiv.org/abs/2011.03395).
- *Status of the counting work:* a careful, small, engineered probe study. The pre-rotation readout transfers better to longer lists, and the long-list loss is largely threshold displacement. Both are consistent with the PE length-generalization literature and with the probe-calibration literature. It is a modest, plausibly novel-in-detail case study, not a general contribution. Astra's reports say as much.

## 3. Classification of the native-study findings

| Finding | Classification |
|---|---|
| Mean-centring raises accuracy when the native threshold is displaced | **Replication** of contextual and batch calibration |
| Constant surface outputs hide different logit-gap rankings | **Replication/extension** (small models, AUC framing) of the separation diagnostic in Label Collapse (2026) and of label-bias work |
| A shift-only correction hurts when the score is inversely oriented | **Instance** of the limitation stated by Gundem et al. Arithmetically it follows from oriented AUC < .5 |
| SmolLM2 answers Yes to both polarities; its margin tracks positivity under the negative question | **Replication** of negated-prompt failure (Jang et al.; Kassner & Schütze) and yes-bias (Dentella et al.; Bhatt & Ivanova), in two specific small checkpoints |
| Class-balance breakpoints | **Elementary algebra** on confusion counts |
| "Impossibility bound" | **Tautology** (triangle inequality / sign symmetry) |
| Vote-based recoverability forecast | **Incremental negative result.** It passed a weak in-distribution gate and failed out of distribution |
| Answer-order reversal of SmolLM2 news AUC (.94 → .40) | **Striking instance** of known order sensitivity. Confounded with topic order in the inverse arm |
| (This review) the Yes-margin tracks sentiment under content-irrelevant questions in both families | Related to domain-label bias (Fei et al.). The specific demonstration on a yes/no first-token margin, with irrelevant questions as a control, is something **I did not find in the targeted search**. Absence of evidence is not proof of priority |

## 4. Strongest defensible novelty claim

> In two sub-billion-parameter instruction-tuned checkpoints, the first-token Yes-minus-No margin behaves largely as a question-independent sentiment score. Its AUC against review sentiment is .79–.97 even for "Is this text written in English?". As a result, a standard label-free mean-centring correction is helpful or harmful depending on the wording of the question. SmolLM2 answers "Yes" to both "is it positive?" and "is it negative?" on every item, so these opposite outcomes are invisible in the outputs. Eight labelled examples remove the harm.

This is a **small, concrete, reproducible cautionary case study**. It extends known label-bias and negation results to an evaluation-practice warning. It is not a new method or a new phenomenon. Its value is mainly educational and as a reproducibility exemplar.

## 5. Separating kinds of value

- **Scientific novelty: low.** The mechanism (shift cannot fix orientation), the behaviour (negation insensitivity, yes-bias) and the diagnostic (label logit gap behind collapsed outputs) are all documented.
- **Educational value: moderate-high.** The worked example is clear, and so are the algebra and the class-balance breakpoint demonstration.
- **Reproducibility value: high.** There are locked protocols, raw scores, byte-identical reruns and a verifier that works offline.
- **Autonomous execution: impressive in process discipline.** That should not be mistaken for scientific depth.
