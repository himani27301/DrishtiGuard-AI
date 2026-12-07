# Model evaluation protocol

No independently measured clinical model metrics are available. Report held-out patient-level splits, dataset provenance, class counts, accuracy, classwise precision/recall/F1, confusion matrix, quadratic weighted kappa and sensitivity/specificity for grade >=2 as a proxy (not macular edema screening). Evaluate exported INT8 model, device latency, quality rejection, calibration, abstention coverage and external device performance. Targets: sensitivity ≥90%, latency <5s. Never substitute upstream notebook results for deployed performance.
