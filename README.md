<div align="center">

# DrishtiGuard AI

**Offline-first retinal screening. Safety-aware Edge AI. Accountable clinical referrals.**

**Team BUGS · PS 19 · Health Tech · CMR HACKFEST 4.0**

![Python](https://img.shields.io/badge/Python-reference%20implementation-3776AB)
![Flutter](https://img.shields.io/badge/Flutter-planned%20Android%20client-02569B)
![TensorFlow Lite](https://img.shields.io/badge/TFLite-export%20pipeline-FF6F00)
![Status](https://img.shields.io/badge/Status-Research%20prototype-teal)

[Architecture](#system-architecture) · [AI methodology](#ai-methodology) · [Datasets](#datasets-and-provenance) · [Metrics](#evaluation-and-metrics) · [Setup](#getting-started) · [Roadmap](#development-roadmap)

</div>

> **Research use only.** This repository is not a validated diagnostic medical device. Candidate predictions must not be used for clinical decisions. Clinical photographs below are authentic educational references, not application outputs.

| Normal retina — EDA06 | Background retinopathy — EDA03 |
|---|---|
| [![Normal retinal fundus photograph](https://upload.wikimedia.org/wikipedia/commons/3/3d/Fundus_photograph-normal_retina_EDA06.JPG)](https://commons.wikimedia.org/wiki/File:Fundus_photograph-normal_retina_EDA06.JPG) | [![Background retinopathy fundus photograph](https://upload.wikimedia.org/wikipedia/commons/c/cb/Fundus_retinopathy_EDA03.JPG)](https://commons.wikimedia.org/wiki/File:Fundus_retinopathy_EDA03.JPG) |

*Genuine clinical fundus photographs, credited to the National Eye Institute, National Institutes of Health (NEI/NIH), public domain in the United States according to the linked Wikimedia Commons records. These are educational reference photographs, not DrishtiGuard predictions or a validated severity-labelled test set. The two photographs are not a bilateral pair from the same patient.*

## Executive summary

DrishtiGuard AI is a research and engineering initiative designed to address diabetic retinopathy (DR) screening in resource-constrained environments. It combines bilateral retinal image acquisition, preliminary image quality assessment, lightweight deep learning, conservative uncertainty handling and a referral lifecycle with identifiable ownership. Its central innovation is not merely predicting a disease category: it is connecting screening to a documented care pathway that can eventually operate in low-connectivity rural settings.

The current repository contains a Python reference implementation and reproducible training/export scripts. The submitted target architecture is a Flutter Android client with on-device INT8 TensorFlow Lite inference, OpenCV, encrypted SQLite and FastAPI synchronization.

## 1. Clinical and operational motivation

Diabetic retinopathy may progress before noticeable symptoms emerge. Community health workers face constraints including limited access to retinal imaging, specialist availability, network connectivity and follow-up coordination. A screening result alone does not demonstrate that the patient received specialist care.

The submitted proposal cites SMART India (2022): 12.5% DR prevalence and 4.0% vision-threatening DR among people with diabetes in India. These are cited proposal figures, not measurements from DrishtiGuard and not percentages of the entire Indian population.

### Stakeholders

| Stakeholder | Proposed benefit |
|---|---|
| Community health worker | Guided acquisition, offline screening and referral ownership |
| Patient | Documented screening and clear next steps |
| Primary health centre | Organized records and pending follow-up lists |
| Eye hospital | Structured clinical referral handoff |
| Programme coordinator | Referral completion and ungradable-image monitoring |

### Design objectives

- Preserve useful screening workflows when internet connectivity is unavailable.
- Reject inadequate images and explicitly flag missing or uncertain eyes.
- Support five-grade DR candidate classification with a lightweight edge model.
- Combine bilateral findings conservatively.
- Generate traceable referrals with ownership, PDF export and completion states.
- Measure both algorithmic performance and referral follow-through.

## 2. Product experience

Actual Android screenshots will be included only after the Flutter application is built and verified. The current executable interface is a local browser-based Python prototype.

| Screen | Intended capability |
|---|---|
| Dashboard | Screening activity, offline state and follow-up tasks |
| Patient registration | Synthetic patient identifier, worker assignment and consent |
| Bilateral capture | Separate left and right fundus images |
| Quality assessment | Focus, exposure and field checks; recapture guidance |
| Results | Per-eye candidate grade, uncertainty and combined review action |
| Referral | Unique identifier, assigned worker and PDF export |
| Follow-up | Acknowledgement, visit confirmation and completion |
| Settings | Proposed English/Telugu language selection and role access |

## System architecture

![System architecture](assets/architecture.svg)

The proposed design separates the acquisition, inference, safety and clinical handoff layers. The local device should remain useful when the network is disconnected; remote communication is reserved for authenticated referral reconciliation.

```mermaid
flowchart TD
 A[Consent and patient ID] --> B[Left and right fundus images]
 B --> C[Image quality gate]
 C -->|Inadequate| R[Recapture or clinical review]
 C -->|Preliminary pass| D[On-device candidate classifier]
 D --> E[Uncertainty gate]
 E -->|Uncertain| R
 E --> F[Bilateral worse-eye assessment]
 F --> G[Referral record and PDF]
 R --> G
 G --> H[Local storage]
 H -. Proposed authenticated sync .-> I[Clinic acknowledgement]
 I --> J[Visit confirmed]
 J --> K[Referral completed]
```

![Screening workflow](assets/screening-workflow.svg)

### Technology stack

| Layer | Current reference | Submitted target |
|---|---|---|
| Interface | Gradio / Python | Flutter / Android |
| Image processing | OpenCV | On-device OpenCV or equivalent |
| Training | TensorFlow / Keras | MobileNetV3Small |
| Inference | LiteRT integration | INT8 TFLite on Android |
| Persistence | SQLite with encrypted payloads | Encrypted SQLite and secure key management |
| Reporting | ReportLab PDF | Local mobile PDF generation |
| Clinic service | Simulated status transitions | FastAPI and authenticated sync |
| Localization | English reference | English and Telugu |

## AI methodology

### 3. Input and preliminary quality assessment

The reference implementation accepts retinal fundus photographs, not ordinary smartphone photographs of the external eye. A suitable clinical optical adapter and supervised capture are necessary for real-world imaging.

The quality heuristic resizes the image to 224 × 224, converts it to grayscale and measures the visible non-dark region, mean intensity and Laplacian variance. Low field coverage, extreme exposure or low focus cause rejection. Thresholds in the source are experimental; they do not establish retinal identity, clinical gradability or optical safety. An EyeQ-trained quality classifier is a proposed improvement.

### 4. Severity model

See the genuine clinical reference photographs at the top of this README. Exact severity grades are not assigned to these photographs.

| Grade | Candidate class |
|---:|---|
| 0 | No DR |
| 1 | Mild non-proliferative DR |
| 2 | Moderate non-proliferative DR |
| 3 | Severe non-proliferative DR |
| 4 | Proliferative DR |

The proposed model uses MobileNetV3Small transfer learning, a lightweight convolutional backbone designed for mobile efficiency. The training script initializes ImageNet weights, freezes the backbone, applies global average pooling and trains a five-class softmax classification head using sparse categorical cross-entropy and Adam. Early stopping monitors validation loss.

```mermaid
flowchart LR
 A[224 × 224 RGB] --> B[MobileNetV3Small backbone]
 B --> C[Global average pooling]
 C --> D[Dense layer: 5 logits]
 D --> E[Softmax scores]
 E --> F[Candidate grade]
 F --> G[Conservative review gate]
```

### 5. Quantization and edge deployment

The training pipeline exports the Keras model to TFLite using representative training images and INT8 input/output tensors. The exported model is then evaluated on held-out images. Quantization is intended to reduce memory and compute costs; actual device latency, size reduction and accuracy changes must be measured rather than assumed.

### 6. Data splitting and leakage prevention

EyePACS left/right image identifiers are grouped into patient identifiers before splitting. The script performs group-separated training, validation and test partitions and asserts that patients do not overlap. The intended external evaluation uses APTOS after dataset overlap checks. Dataset coverage, device shift, class imbalance and per-grade performance must be reported.

### 7. Safety and abstention

Softmax scores are not calibrated probabilities of clinical correctness. The current inference wrapper conservatively routes every unvalidated candidate prediction to review. Future work includes calibration on a dedicated validation partition, clinically approved thresholds, out-of-distribution testing and risk-versus-coverage analysis.

| Example scenario | Required conservative outcome |
|---|---|
| Missing left or right image | Incomplete; review required |
| Ungradable image | Recapture or review |
| Model missing or fails | Review; no invented prediction |
| Uncertain eye | Clinical review |
| Higher candidate grade in one eye | Preserve worse-eye information for review |
| Both candidates appear low risk | No clinical clearance from this prototype |

## 8. Closed-loop referral management

The local reference generates a unique referral ID, stores a synthetic patient identifier and worker assignment, and produces a demonstration PDF. Referral statuses are manually simulated locally; real clinic acknowledgement and authenticated synchronization are not implemented yet.

```mermaid
stateDiagram-v2
 [*] --> Awaiting_visit
 Awaiting_visit --> Clinic_acknowledged
 Clinic_acknowledged --> Visit_confirmed
 Visit_confirmed --> Completed
 Completed --> [*]
```

Invalid state transitions are blocked by the reference implementation. The proposed clinic service should support idempotency keys, retry-safe synchronization, authenticated role access, acknowledgement timestamps and overdue escalation. A 30-day referral completion metric should distinguish genuine clinic-confirmed visits from local simulated updates.

## Datasets and provenance

| Resource | Intended use | Access |
|---|---|---|
| EyePACS | Patient-grouped supervised training and internal evaluation | [Kaggle competition](https://www.kaggle.com/c/diabetic-retinopathy-detection) |
| APTOS 2019 | Independent external image evaluation, subject to overlap checks | [Kaggle competition](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data) |
| EyeQ | Research into retinal image quality labels | [Original repository](https://github.com/HzFu/EyeQ) |
| Diabetic Retinopathy reference | Optional locally extracted legacy TFLite model | [Upstream project](https://github.com/ArafatRohan93/Diabetic_Retinopathy) |
| quickD / DR | Comparative mobile and reporting workflow reference | [Upstream project](https://github.com/muhdlaziem/DR) |

No restricted dataset images, real patient data or third-party pretrained weights are redistributed here. Check applicable licenses, competition terms and attribution requirements before downloading or reusing assets. The embedded NEI/NIH photographs are external public-domain educational references with source attribution; technical architecture diagrams are schematic.

## Evaluation and metrics

**No independently verified clinical model performance or Android latency measurement has been produced yet.** The values below are targets and reporting requirements, not achieved results.

| Metric | Definition / target | Current result |
|---|---|---|
| Accuracy | Correct predictions / all predictions | Not measured |
| Precision | TP / (TP + FP), per class | Not measured |
| Recall | TP / (TP + FN), per class | Not measured |
| F1 | Harmonic mean of precision and recall | Not measured |
| Grade ≥2 sensitivity | Recall for referable-DR grade proxy; target ≥90% | Not measured |
| Grade ≥2 specificity | TN / (TN + FP) for grade proxy | Not measured |
| Quadratic weighted kappa | Ordinal agreement with reference labels | Not measured |
| Confusion matrix | Five-by-five true/predicted counts | Pending training |
| Calibration | Reliability curves and calibration error | Planned |
| Abstention coverage | Fraction receiving a candidate decision under threshold policy | Planned |
| Ungradable rate | Fraction of images failing quality assessment | Pending validation |
| On-device inference | Target <5 seconds on representative Android hardware | Not measured |
| Referral completion | Confirmed visits within 30 days / eligible referrals | Pilot target only |

Grade ≥2 is an experimental severity-based proxy; this model does not independently screen for diabetic macular edema. The evaluation script writes actual classification results and a confusion matrix to `models/metrics.json` after successful training and export. No upstream reported accuracy should be represented as DrishtiGuard performance.

### Validation protocol

1. Verify image labels, patient grouping, dataset terms and split integrity.
2. Record class distributions and training configuration.
3. Train on training data and tune only on validation data.
4. Evaluate the exported INT8 artifact on untouched test data.
5. Perform external evaluation and report uncertainty intervals.
6. Assess calibration, ungradable inputs and abstention behavior.
7. Benchmark memory, latency and offline operation on actual Android hardware.
8. Obtain specialist validation before any clinical pilot.

## 9. Privacy, security and deployment boundaries

The Python demo encrypts referral payloads using Fernet and stores them in SQLite. Its encryption key lives locally beside the database, and exported PDFs are plaintext. This is a demonstration of encrypted payload handling, not production-grade database encryption or key management. Use synthetic patient identifiers only.

Production requirements include Android Keystore-backed keys, full database encryption, authenticated roles, explicit consent, audit trails, retention policies, encrypted transport and controlled report sharing. The clinical adapter must be approved for supervised retinal capture; never use DIY illumination on people.

## 10. Repository structure

```text
DrishtiGuard-AI/
├── ai/
│   ├── train.py
│   ├── eyepacs_manifest.py
│   └── requirements.txt
├── assets/
│   ├── banner.svg
│   ├── architecture.svg
│   ├── screening-workflow.svg
│   ├── severity-scale.svg
│   └── android-concept.svg
├── docs/
│   ├── datasets.md
│   ├── model_metrics.md
│   ├── roadmap.md
│   └── setup.md
├── tests/
│   ├── test_core.py
│   └── test_workflow.py
├── app.py
├── core.py
├── prepare_baseline.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting started

### Windows / PowerShell

```powershell
git clone https://github.com/himani27301/DrishtiGuard-AI.git
cd DrishtiGuard-AI
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Access the localhost address printed by Gradio. The demo can exercise missing-model and referral behavior without weights; it will not generate a diagnosis when inference is unavailable.

### Training and evaluation

Obtain the authorized EyePACS images and labels separately. Use a manifest with real patient group identifiers; never fabricate groups.

```bash
python -m pip install -r ai/requirements.txt
python ai/eyepacs_manifest.py path/to/trainLabels.csv path/to/train_images
python ai/train.py manifest.csv --epochs 12
```

Expected outputs upon successful execution: `models/dr.keras`, `models/dr.tflite`, `models/metrics.json`.

### Software tests

```bash
python -m unittest discover -s tests -v
```

The test source covers rejection of dark and bright images, missing-eye handling, uncertainty, worse-eye aggregation, consent, referral PDF creation, invalid transitions and inference failures. The currently published revision has not been independently executed in this GitHub session; test source is not evidence of passing clinical or software validation.

## Development roadmap

| Component | Status |
|---|---|
| Python screening and referral reference | Source published |
| Basic quality checks and conservative safety logic | Source published |
| Training, quantization and evaluation | Source published; training pending |
| Android design | Proposed workflow documented |
| Flutter Android client and installable APK | Pending |
| Validated model weights and clinical metrics | Pending |
| EyeQ quality classifier and calibration | Pending |
| Bilingual UI and secure role access | Pending |
| FastAPI clinic service and retry-safe sync | Pending |
| External evaluation and supervised clinical pilot | Pending |

## 11. Research references and further reading

- SMART India population-based study (2022), cited in the submitted proposal for DR prevalence among people with diabetes: [PubMed search](https://pubmed.ncbi.nlm.nih.gov/?term=SMART+India+diabetic+retinopathy+prevalence+2022).
- Natarajan et al. (2019), offline AI smartphone-based DR screening: [PubMed search](https://pubmed.ncbi.nlm.nih.gov/?term=Natarajan+offline+artificial+intelligence+diabetic+retinopathy+2019).
- RSSDI / VRSI screening guidance: [PubMed search](https://pubmed.ncbi.nlm.nih.gov/?term=RSSDI+VRSI+diabetic+retinopathy+screening).
- Howard et al., *Searching for MobileNetV3*: [arXiv:1905.02244](https://arxiv.org/abs/1905.02244).
- EyeQ project and accompanying image quality research: [GitHub](https://github.com/HzFu/EyeQ).
- [TensorFlow Lite / LiteRT documentation](https://ai.google.dev/edge/litert).
- [Flutter documentation](https://docs.flutter.dev/).
- [OpenCV documentation](https://docs.opencv.org/).
- [FastAPI documentation](https://fastapi.tiangolo.com/).

## 12. Supporting documentation

[Data provenance](docs/datasets.md) · [Model evaluation protocol](docs/model_metrics.md) · [Setup instructions](docs/setup.md) · [Development roadmap](docs/roadmap.md)

---

<div align="center">

**DRISHTIGUARD AI — TEAM BUGS**

*Building a safer bridge between retinal screening and specialist care.*

Research prototype • No clinical use without appropriate validation and approvals

</div>
