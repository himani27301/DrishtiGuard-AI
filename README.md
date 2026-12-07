# DrishtiGuard AI

**Retinal screening that works offline. Referrals that don’t end at detection.**

Team BUGS · PS 19 · CMR HACKFEST 4.0

An offline-first, safety-aware Edge AI research platform for diabetic retinopathy screening, bilateral retinal assessment, quantized deep learning and closed-loop referral management in resource-constrained healthcare settings.

> Research prototype only. Not a medical device. No clinical clearance or validated diagnostic claims.

![DrishtiGuard architecture](assets/architecture.svg)

## Clinical motivation
Rural screening programs face specialist shortages, inconsistent connectivity and incomplete referral follow-through. DrishtiGuard proposes a workflow that connects screening to documented clinical review rather than treating a positive AI prediction as the endpoint.

## Architecture
```mermaid
flowchart TD
 A[Fundus images: both eyes] --> B[Quality gate]
 B --> C[On-device five-grade classifier]
 B --> R[Recapture or review]
 C --> D[Uncertainty gate]
 D --> E[Worse-eye triage]
 D --> R
 E --> F[Referral PDF and local records]
 R --> F
 F --> G[Clinic acknowledgement and follow-up: planned]
```

## Implementation status
The Python reference prototype provides basic image quality checks, candidate inference integration, safety abstention, local referral records and PDF export. Flutter Android delivery, clinical-grade quality validation, calibrated confidence, encrypted SQLite and reliable clinic synchronization remain development goals. No trained MobileNetV3 weights or APK are currently verified.

## Dataset sources
- [EyePACS](https://www.kaggle.com/c/diabetic-retinopathy-detection): training with patient-level grouping.
- [APTOS 2019](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data): proposed external evaluation.
- [EyeQ](https://github.com/HzFu/EyeQ): quality assessment research.

## Evaluation targets (not achieved results)
| Metric | Target / status |
|---|---|
| Referable DR sensitivity | ≥90% target |
| On-device latency | <5 seconds target |
| Accuracy, specificity, F1, QWK | Not measured |
| Ungradable rate | Measure in supervised evaluation |
| Referral completion | Track within 30 days |

## Safety
Ungradable, missing or uncertain eyes must not receive negative clearance. Use only synthetic patient data and properly licensed fundus images. Clinical thresholds, optical safety and external device performance require specialist validation.

## Technical implementation
- **AI:** MobileNetV3Small transfer learning; 224 × 224 RGB input; five-class softmax; representative-dataset INT8 conversion; group-separated evaluation of the exported TFLite model.
- **Image quality:** preliminary OpenCV field, exposure and Laplacian focus heuristics; retinal identity and clinical gradability are not established.
- **Safety:** missing, ungradable and uncertain inputs route to review; candidate scores are not calibrated clinical probabilities.
- **Reference UI:** local Gradio workflow with simulated referral lifecycle and PDF output.
- **Privacy:** encrypted referral payloads in local SQLite, demo key stored locally; production encryption, role access and secure sync are planned.

## Repository guide
| Path | Purpose |
|---|---|
| `app.py` | Local research screening and referral workflow |
| `core.py` | Quality, inference and safety rules |
| `ai/train.py` | Training, INT8 export and evaluation |
| `ai/eyepacs_manifest.py` | Patient-grouped dataset manifest |
| `tests/` | Automated software safety and workflow tests |
| `assets/architecture.svg` | System architecture visual |
| [Setup](docs/setup.md) | Installation and training commands |
| [Data provenance](docs/datasets.md) | Dataset and upstream project attribution |
| [Metrics](docs/model_metrics.md) | Evaluation protocol and targets |
| [Roadmap](docs/roadmap.md) | Submitted mobile architecture and remaining work |

## Reproducibility
Run `python -m unittest discover -s tests -v` after dependency installation. Model training produces `models/metrics.json` and a TFLite model. No measured accuracy or mobile latency is claimed in this repository until reproducible evaluation is completed. Third-party weights and datasets are intentionally not redistributed.
