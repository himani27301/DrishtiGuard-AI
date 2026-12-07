# DrishtiGuard AI

**Retinal screening that works offline. Referrals that don’t end at detection.**

Team BUGS · PS 19 · CMR HACKFEST 4.0

An offline-first, safety-aware Edge AI research platform for diabetic retinopathy screening, bilateral retinal assessment, quantized deep learning and closed-loop referral management in resource-constrained healthcare settings.

> Research prototype only. Not a medical device. No clinical clearance or validated diagnostic claims.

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
