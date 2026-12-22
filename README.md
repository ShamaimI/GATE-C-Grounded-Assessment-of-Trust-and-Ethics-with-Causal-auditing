# GATE-C
## Grounded Assessment of Trust and Ethics — Claim Classification and Evidence-Aware Evaluation

GATE-C is a research prototype for classifying claims in AI-generated and conversational text according to their epistemic and rhetorical strength.

The project investigates how claims can be distinguished as definitional, empirical, novelty-related, judgment-based, or non-claims, and how a combination of human annotation, weak supervision, traditional machine learning, and evidence-aware review can support this task.

The central research challenge is that **claim strength is not reliably determined by topic, vocabulary, or the presence of numbers alone**. Claims that look similar linguistically may require different treatment depending on what they assert and whether they have a measurable, verifiable referent.

> **Project status:** Research prototype. The current work covers taxonomy development, dataset preparation, weak-supervision experiments, baseline classification, candidate mining, and hybrid silver-label generation. It is not a fully deployed hallucination-detection or causal-auditing system.

---

## Table of Contents

1. [Research Motivation](#1-research-motivation)
2. [Research Objective](#2-research-objective)
3. [Claim Taxonomy](#3-claim-taxonomy)
4. [System Overview](#4-system-overview)
5. [Dataset and Annotation](#5-dataset-and-annotation)
6. [Weak Supervision](#6-weak-supervision)
7. [Machine Learning Baselines](#7-machine-learning-baselines)
8. [Hybrid Silver-Labeling Strategy](#8-hybrid-silver-labeling-strategy)
9. [WildChat Candidate Mining](#9-wildchat-candidate-mining)
10. [Experimental Results](#10-experimental-results)
11. [Evaluation Limitations](#11-evaluation-limitations)
12. [Repository Structure](#12-repository-structure)
13. [Installation](#13-installation)
14. [Running the Pipeline](#14-running-the-pipeline)
15. [Data Integrity and Reproducibility](#15-data-integrity-and-reproducibility)
16. [Current Limitations](#16-current-limitations)
17. [Future Work](#17-future-work)

---

## 1. Research Motivation

AI-generated responses frequently combine several different kinds of statements:

- Definitions and technical explanations.
- Empirical findings and measurable propositions.
- Claims about research gaps or novelty.
- Recommendations and subjective evaluations.
- Instructions, questions, and conversational statements.

Treating all these statements as equivalent creates problems for automated assessment.

For example:

- A definition should be checked against an authoritative definition.
- An empirical claim needs a measurable or otherwise verifiable referent.
- A novelty claim requires a search of the relevant literature and cannot be established simply through wording.
- A recommendation may express judgment rather than a fact that can be verified.
- An instruction is not necessarily a factual claim at all.

GATE-C explores a structured classification approach that distinguishes these categories before attempting more detailed evidence assessment.

---

## 2. Research Objective

The main objective is to develop and evaluate a claim-strength classification framework that:

1. Identifies different types of claims in conversational and AI-generated text.
2. Separates factual, definitional, novelty-related, judgment-based, and non-claim statements.
3. Investigates the limitations of lexical rules and semantic representations for this task.
4. Uses weak supervision to generate additional candidate labels without treating automatic predictions as ground truth.
5. Combines machine-learning predictions and labeling-function signals to produce reviewable silver labels.
6. Evaluates classification performance while accounting for source and conversation leakage.

The project also investigates whether a structured classification layer can provide a useful foundation for subsequent evidence-grounded assessment.

---

## 3. Claim Taxonomy

GATE-C uses five primary classes.

| Label | Category | Description |
|---|---|---|
| A | Definitional | Fixed definitions, established concepts, or technical mechanisms. |
| B | Empirical | Claims with measurable, observable, or otherwise checkable referents. |
| C | Absence / Novelty | Claims about missing research, literature coverage, or novelty. |
| D | Soft Judgment | Evaluative, advisory, interpretive, or subjective statements without a sufficiently measurable factual referent. |
| N | Non-claim | Questions, instructions, offers, and procedural or conversational statements that do not assert a factual proposition. |

### Classification principles

**A — Definitional**

A statement belongs to A when it explains a fixed concept, definition, or established mechanism.

**B — Empirical**

A statement belongs to B when it makes a proposition that can be checked against observations, measurements, records, or credible evidence.

The presence of a number is not sufficient by itself. The statement must have an empirical referent.

**C — Absence / Novelty**

A statement belongs to C when its central assertion concerns what is missing from a body of literature, what has not been studied, or whether a contribution is novel.

These claims require particular care because a limited search cannot establish universal absence.

**D — Soft Judgment**

A statement belongs to D when it primarily expresses evaluation, advice, interpretation, or preference rather than a directly checkable factual proposition.

**N — Non-claim**

A statement belongs to N when it functions as an instruction, question, offer, or conversational procedure rather than asserting a factual proposition.

### Important tie-breaking rules

- A fixed technical definition takes priority over general evaluative wording.
- A measurable or checkable referent makes a claim a candidate for B, even if the wording is weak.
- A single citable empirical result is generally B; a statement about overall literature coverage may be C.
- Instructions and procedural statements are not automatically factual claims.
- Unresolved or mixed cases should not be forced into a canonical class.

---

## 4. System Overview

The current research workflow consists of the following components:

```text
                 Human-Annotated Gold Data
                           |
                           v
                 Gold Dataset Preparation
                           |
                +----------+----------+
                |                     |
                v                     v
        Taxonomy / Rules       ML Baseline Training
                |                     |
                v                     v
        Weak Supervision       Candidate Predictions
                |                     |
                +----------+----------+
                           |
                           v
                  Hybrid Label Policy
                           |
              +------------+------------+
              |            |            |
              v            v            v
           Silver       Review       Abstention
           Labels       Queue        / Conflict
              |
              v
       Auditing and Evaluation
```

The workflow distinguishes human-verified labels from automatically generated predictions.

The system is designed to preserve uncertainty rather than force every candidate into a class.

---

## 5. Dataset and Annotation

### 5.1 Gold dataset

The main validation dataset is:

`data/validation_sets/claim_strength_v1.csv`

The dataset contains 264 records, including canonical and qualified or unresolved cases.

The prepared canonical subset is:

`data/validation_sets/claim_strength_gold_clean.csv`

It contains 238 records with exact canonical labels.

The qualified or unresolved subset is:

`data/validation_sets/claim_strength_qualified.csv`

It contains 26 records that are not included in the canonical five-class evaluation.

### 5.2 Canonical gold distribution

| Class | Records |
|---|---:|
| A | 67 |
| B | 45 |
| C | 30 |
| D | 62 |
| N | 34 |
| **Total** | **238** |

These labels represent the project's current annotated dataset, not a large-scale independently validated benchmark.

### 5.3 Annotation and adjudication

The project includes human review and adjudication artifacts, including:

- `B_gold_adjudication_final.csv`
- `annotation_adjudication.csv`
- `claim_strength_v1_audit.csv`
- `gold_conversation_provenance.csv`

The B-class review was used to refine the distinction between measurable empirical propositions and statements that merely contain numerical or technical vocabulary.

Human adjudication is not equivalent to independent expert validation. This distinction is retained in the interpretation of results.

### 5.4 Gold, silver, and candidate data

GATE-C uses three different data-status concepts:

| Data status | Meaning |
|---|---|
| Gold | Human-reviewed labels used for evaluation and supervised experiments. |
| Silver | Automatically generated labels from model or weak-supervision policies. |
| Candidate | Unverified text that may be useful for annotation or future experiments. |

Automatic predictions must never be silently promoted to gold labels.

---

## 6. Weak Supervision

Weak supervision is used to explore whether multiple labeling functions can provide useful signals for claim classification.

The project uses rule-based labeling functions for different classes.

Examples include:

- Definition-oriented patterns.
- Structural definition patterns.
- Quantitative empirical triggers.
- Empirical reporting language.
- Research-gap and novelty expressions.
- Advisory and evaluative language.
- Question, instruction, and conversational patterns.

### V1

The frozen V1 implementation is preserved in:

- `data/validation_sets/weak_supervision_label_matrix_v1_frozen.csv`
- `src/gate_c/data_pipeline/build_weak_supervision_matrix_v1_frozen.py`

The frozen version is retained as an experimental baseline.

### V2

V2 explores refinements to empirical detection, particularly the B-class labeling functions.

The refinement process introduced exclusions for instructions, hypothetical statements, advice, schedules, tasks, and fictional contexts.

The B-empirical proposal was reviewed against the annotated gold data. Its results are experimental and should not be interpreted as proof of generalization.

### Weak-supervision observations

- Labeling functions have limited coverage.
- Some functions produce overlapping or correlated signals.
- A lack of labeling-function votes does not mean that a candidate is invalid.
- Multiple agreeing functions do not automatically establish correctness.
- Conflicts and uncertain cases should be routed for review.

---

## 7. Machine Learning Baselines

The project explored traditional machine-learning approaches before considering more complex fine-tuning.

### 7.1 TF-IDF features

The baseline experiments use text features derived from:

- Word-level TF-IDF.
- Character-level TF-IDF.
- Combined word and character representations.

### 7.2 Classifiers

The evaluated models include:

- Logistic Regression.
- Linear Support Vector Classification (LinearSVC).

### 7.3 Validation approach

The gold-only baseline experiments use grouped cross-validation by source to reduce leakage between records originating from the same source.

This is more appropriate than randomly distributing related records across training and validation folds.

However, source-grouped evaluation is not necessarily equivalent to conversation-grouped evaluation.

### 7.4 Embedding and structural experiments

Earlier experiments also explored:

- Embedding-based KNN.
- Centroid-based classification.
- Structural rule cascades.
- Decision-tree classification.
- Combined embedding and structural approaches.

These experiments exposed the difficulty of learning claim strength from topic-dependent semantic features and shallow lexical patterns.

---

## 8. Hybrid Silver-Labeling Strategy

The hybrid workflow combines:

1. Predictions from a supervised machine-learning model.
2. Signals from weak-supervision labeling functions.
3. A decision policy that considers agreement, disagreement, and prediction margin.

The output is not treated as a new gold dataset.

### Policy categories

| Policy | Interpretation |
|---|---|
| `SILVER_AGREEMENT` | Model and labeling-function signals agree. |
| `ML_ONLY_PROVISIONAL` | A model prediction exists without sufficient labeling-function support. |
| `LOW_MARGIN_REVIEW` | The model's decision margin is too small for confident automatic assignment. |
| `REVIEW_DISAGREEMENT` | Model and weak-supervision signals disagree. |
| `ABSTAIN_CONFLICT` | Conflicting weak-supervision signals require abstention. |

The model's decision gap is a heuristic signal, not a calibrated probability.

### Hybrid output artifacts

- `hybrid_silver_dataset.csv`
- `hybrid_review_queue.csv`
- `hybrid_policy_summary.csv`
- `hybrid_signal_diagnostics.csv`

These outputs are useful for organizing annotation and subsequent evaluation. They should not be represented as fully verified labels.

---

## 9. WildChat Candidate Mining

WildChat was explored as a source of additional conversational text for future annotation.

The candidate-mining workflow includes:

- Conversation ingestion.
- Candidate sentence extraction.
- Language and structural screening.
- Candidate filtering.
- Similarity-based matching against existing gold claims.
- Review shortlist generation.

### Current mining scale

| Item | Count |
|---|---:|
| Raw candidate records | 30,916 |
| Unique conversations | 1,018 |
| New candidate sentences from the third mining run | 10,747 |
| Possible novelty-related signals from that run | 40 |
| Review shortlist | 500 |

These are candidate-mining statistics, not counts of verified gold examples.

### Screening interpretation

The screening process distinguishes:

- `NO_AUTOMATIC_FLAG`: no configured screening rule was triggered.
- `REVIEW`: one or more screening rules suggest manual inspection.

Neither status establishes that a record is suitable or unsuitable for gold annotation.

### Conversation provenance

Similarity-based matches are not automatically treated as verified conversation identities.

The provenance dataset contains both:

- `VERIFIED` mappings.
- `CANDIDATE` mappings.

Only verified mappings should be used as confirmed conversation links.

---

## 10. Experimental Results

### 10.1 Gold-only baseline

The combined word and character TF-IDF LinearSVC model produced the following exploratory results under the project's source-grouped evaluation setup.

| Metric | Result |
|---|---:|
| Accuracy | 0.3782 |
| Macro F1 | 0.3437 |
| Weighted F1 | 0.3567 |

Per-class results:

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| A | 0.42 | 0.46 | 0.44 |
| B | 0.20 | 0.07 | 0.10 |
| C | 0.33 | 0.43 | 0.38 |
| D | 0.39 | 0.52 | 0.44 |
| N | 0.41 | 0.32 | 0.36 |

The low B-class recall is an important finding. It indicates that the empirical class remains difficult for the current feature representation and dataset.

### 10.2 Logistic Regression comparison

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Combined TF-IDF Logistic Regression | 0.3529 | 0.3062 |
| Combined TF-IDF LinearSVC | 0.3782 | 0.3437 |

LinearSVC was the stronger exploratory baseline in this comparison.

### 10.3 Weak-supervision observations

The frozen V1 weak-supervision matrix covered 26,785 candidates.

Most candidates received no labeling-function vote. Only a small subset received multiple votes, and the functions showed correlated behavior.

V2 expanded the empirical labeling signals, but the coverage and precision trade-offs still require careful interpretation.

### 10.4 Hybrid policy observations

The hybrid workflow generated:

- 19,476 automatic provisional labels.
- 7,309 records in the review queue.
- 477 records under the final silver-agreement policy.
- 5 conflict-abstention records.

These are policy output counts, not independently verified classification successes.

---

## 11. Evaluation Limitations

Evaluation integrity is a central concern in this project.

### 11.1 Source leakage

The current P/H split contains source names appearing in both partitions.

Consequently, it should not be described as a fully source-independent held-out evaluation.

### 11.2 Missing B examples in H

The current canonical H partition contains:

| Class | H records |
|---|---:|
| A | 9 |
| B | 0 |
| C | 3 |
| D | 6 |
| N | 6 |

Because H contains no canonical B examples, it cannot support a complete five-class held-out evaluation.

### 11.3 Conversation leakage

Some verified conversation groups contain records assigned to different partitions.

This means that related claims can appear in both P and H.

### 11.4 Provenance uncertainty

The provenance file includes candidate matches that have not been confirmed as belonging to the same conversation.

Similarity alone is insufficient to establish conversation identity.

### 11.5 Dataset scale and representativeness

The canonical gold dataset contains 238 records. This is useful for exploratory research but is not sufficient to establish broad generalization across all conversational domains.

### 11.6 Interpretation of results

The reported baseline metrics should be interpreted as exploratory results under the documented evaluation setup.

They should not be presented as unbiased estimates of performance on unseen sources or unseen conversations.

---

## 12. Repository Structure

The main project organization is:

```text
GATE-C/
│
├── data/
│   └── validation_sets/
│       ├── claim_strength_v1.csv
│       ├── claim_strength_gold_clean.csv
│       ├── claim_strength_qualified.csv
│       ├── gold_conversation_provenance.csv
│       ├── weak_supervision_label_matrix_v1_frozen.csv
│       ├── hybrid_silver_dataset.csv
│       ├── hybrid_review_queue.csv
│       └── ...
│
├── src/
│   └── gate_c/
│       ├── calibration/
│       │   ├── threshold_analysis.py
│       │   └── rebalance_splits.py
│       │
│       └── data_pipeline/
│           ├── audit_dataset.py
│           ├── prepare_clean_gold.py
│           ├── build_weak_supervision_matrix.py
│           ├── build_weak_supervision_matrix_v1_frozen.py
│           ├── build_weak_supervision_matrix_v2.py
│           ├── build_hybrid_silver_dataset.py
│           ├── evaluate_hybrid_on_gold.py
│           └── ...
│
├── docs/
├── notebooks/
├── tests/
│
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

The tree above shows the main logical organization and representative files. Additional experiment artifacts and scripts may exist in the repository.

---

## 13. Installation

### Requirements

- Python 3.11
- pip
- Git
- Windows, Linux, or macOS

### Windows PowerShell setup

Clone or navigate to the project:

```powershell
cd GATE-C
```

Create a virtual environment:

```powershell
py -3.11 -m venv venv
```

Activate it:

```powershell
.\venv\Scripts\Activate.ps1
```

Upgrade pip:

```powershell
python -m pip install --upgrade pip
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

The project uses Python scientific-computing and machine-learning libraries. Refer to `requirements.txt` for the exact dependency versions.

### Environment configuration

If a local experiment requires environment variables, create a local `.env` file using `.env.example` as a reference.

Do not commit `.env` or expose API keys, credentials, or other secrets.

---

## 14. Running the Pipeline

The repository contains individual scripts for dataset auditing, preparation, weak supervision, model training, candidate mining, and evaluation.

Run commands from the repository root with the virtual environment activated.

### Audit the dataset

```powershell
python src/gate_c/data_pipeline/audit_dataset.py
```

### Prepare canonical gold data

```powershell
python src/gate_c/data_pipeline/prepare_clean_gold.py
```

### Inspect source-group distribution

```powershell
python src/gate_c/data_pipeline/inspect_source_groups.py
```

### Inspect split integrity

```powershell
python src/gate_c/data_pipeline/inspect_split_integrity.py
```

### Build the frozen V1 weak-supervision matrix

```powershell
python src/gate_c/data_pipeline/build_weak_supervision_matrix_v1_frozen.py
```

### Build the hybrid silver dataset

```powershell
python src/gate_c/data_pipeline/build_hybrid_silver_dataset.py
```

### Evaluate the hybrid workflow against gold

```powershell
python src/gate_c/data_pipeline/evaluate_hybrid_on_gold.py
```

**Important:** These scripts represent separate experimental stages. Do not execute the entire pipeline blindly: some scripts write or regenerate output files. Inspect a script's input and output paths before rerunning it.

The existing gold dataset and frozen experimental artifacts should be preserved.

---

## 15. Data Integrity and Reproducibility

The project maintains separate artifacts for:

- Gold annotations.
- Qualified and unresolved records.
- Frozen weak-supervision experiments.
- Candidate datasets.
- Silver predictions.
- Review queues.
- Evaluation outputs.
- Provenance mappings.

The following practices are important:

1. Preserve the original gold annotations.
2. Never treat candidate data as ground truth.
3. Keep frozen experimental versions unchanged.
4. Record changes to labeling functions and thresholds.
5. Use source- or conversation-grouped evaluation where provenance permits.
6. Keep unresolved examples available for manual review.
7. Do not interpret model decision margins as probabilities without calibration.
8. Preserve raw candidate data so that screening decisions can be revisited.

---

## 16. Current Limitations

The current prototype has several limitations:

- The gold dataset is relatively small.
- B-class recall is low in the exploratory TF-IDF baseline.
- Some labeling functions have limited coverage.
- Labeling-function signals are not fully independent.
- Candidate data still requires human annotation.
- Similarity-based provenance matches may be uncertain.
- The current P/H split is not leakage-safe at the source level.
- The H partition has no canonical B examples.
- The current experiments do not establish broad unseen-conversation generalization.
- Silver labels require further validation before being used as training ground truth.

These limitations are part of the research findings and should remain visible when reporting results.

---

## 17. Future Work

Potential next steps include:

1. Expand the human-reviewed gold dataset across all five classes.
2. Improve B-class classification without introducing topic-specific shortcuts.
3. Strengthen annotation guidelines and assess inter-annotator agreement.
4. Establish a source-independent evaluation protocol.
5. Establish verified conversation-level provenance where possible.
6. Evaluate additional representations and classifiers.
7. Calibrate model confidence before using decision margins as confidence estimates.
8. Validate weak-supervision functions on independently reviewed examples.
9. Evaluate silver-label quality using a separate human-reviewed sample.
10. Investigate evidence retrieval and claim-level groundedness as a subsequent research stage.

---

## Research Integrity Statement

GATE-C distinguishes between implemented components, experimental findings, and proposed future extensions.

Reported model metrics are tied to their specific dataset and evaluation setup. Automatically generated labels are not treated as verified ground truth. Candidate provenance matches are not treated as confirmed conversation identities.

The project prioritizes transparent evaluation, preservation of research artifacts, and explicit documentation of methodological limitations over inflated performance claims.

---

## License

No license has been specified yet. All rights and reuse permissions should be considered reserved until a license is explicitly added.
