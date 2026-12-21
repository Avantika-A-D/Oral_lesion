# Needs & Requirements: Oral Lesion Screening (Grad-CAM, uncertainty-aware, EfficientNetB0)

Source paper: "A Grad-CAM-Guided, Uncertainty-Aware Deep Learning Framework for Multi-Class Oral Lesion
Screening Across Datasets" (Raja S. et al.). Its Sections IV (Results) and V (Conclusion) are EMPTY: the
paper gives no numeric results, hyperparameters or dataset names. Items are tagged [Paper] or [Assumed].

## 0. Approved decisions
| Topic | Decision |
|---|---|
| Framework | TensorFlow / Keras |
| Datasets | NDB-UFES (doi:10.17632/bbmmm4wgr8) + Rahman oral histopathology (doi:10.17632/ftmp4cvtmb). Both H&E histopathology, open (CC BY 4.0 on Mendeley; verify). |
| Modality | `modality` kept as a manifest field. Currently all `histopathology`. Clinical-photo track is a future extension. |
| Targets | No paper targets exist. Report all metrics; provisional goals: macro-F1 >= 0.80, per-class OvR AUC >= 0.90, ECE <= 0.10. Goals are reported, not hard gates, given the tiny dataset. |
| Uncertainty | Softmax confidence + temperature scaling + review flag. MC-Dropout / ensembles optional in Phase 4. |
| Frontend | React (Vite) |
| Compute | Colab / Kaggle GPU for training; VS Code locally for code + CPU tests |

## 1. Summary
**Problem [Paper].** Oral cancer screening relies on visual exam and biopsy: slow and clinician-dependent.
Existing AI work suffers from image-quality variation, small datasets, class imbalance, source differences,
and predictions without explanation.

**Solution [Paper].** 4-class classifier: Normal, OPMD, Oral Epithelial Dysplasia, OSCC.
Preprocessing: resize 224x224, intensity normalization, noise removal (abstract only), online augmentation
(rotation, flip, zoom). Patient-level split 80/10/10 (Fig. 2). EfficientNetB0 with ImageNet transfer learning,
fine-tuned, Dense + Softmax head. Grad-CAM heatmaps. Predicted class + confidence score; low-confidence cases
flagged for specialist review. Metrics: accuracy, precision, recall, specificity, F1, ROC-AUC, confusion matrix.
Screening aid only; not a replacement for diagnosis or biopsy.

**Label mapping [Assumed].** Normal = normal epithelium (Rahman). OPMD = leukoplakia WITHOUT dysplasia (NDB-UFES).
Dysplasia = leukoplakia WITH dysplasia (NDB-UFES). OSCC = carcinoma (both).

**Dataset facts.** NDB-UFES: 237 images / 69 patients (OSCC 91, with dysplasia 89, without 57), 2048x1536.
Rahman: 1,224 images (100x: 89 normal + 439 OSCC; 400x: 201 normal + 495 OSCC), 230 patients, NO patient IDs shipped.

**Known dataset risks.**
1. Source shortcut: Normal only from Rahman; OPMD/Dysplasia only from NDB-UFES (stain/scanner may leak the label).
2. Rahman has no patient IDs: images become per-image groups (`per_image_proxy`), so same-patient leakage is possible.
3. Severe imbalance (~290 Normal, 57 OPMD, 89 Dysplasia, ~1025 OSCC).
4. Whole 2048x1536 images resized to 224x224 lose cellular detail.

## 2. Requirements
### Functional
- FR-1 Ingest images + metadata (image_id, patient_id, label, modality, source, magnification).
- FR-2 Validate files (readable, min size, allowed labels, patient id present, exact duplicates).
- FR-3 Patient-level stratified 80/10/10 split, fixed seed, zero patient overlap, persisted manifest.
- FR-4 Resize to 224x224 + normalization (EfficientNet preprocessing by default).
- FR-5 Configurable noise removal (ablate on/off).
- FR-6 Online augmentation (rotation, flip, zoom), TRAIN ONLY.
- FR-7 EfficientNetB0 (ImageNet weights) + Dense/Softmax head; two-stage training (frozen head, then partial unfreeze).
- FR-8 Output predicted class, 4 probabilities, confidence = max probability.
- FR-9 Review flag for confidence below a threshold chosen on validation data.
- FR-10 Grad-CAM heatmap + overlay (last conv layer `top_conv`).
- FR-11 Metrics: accuracy, per-class + macro precision/recall/F1, specificity (OvR), ROC-AUC (OvR), confusion matrix.
- FR-12 Screening outcome (routine vs priority follow-up) with "not a diagnosis" disclaimer.
- FR-13 Cross-dataset evaluation (e.g. train on one source, test on another for OSCC) + source-predictability test.
- FR-14 [Assumed] Patch-based option: tile large images, predict per patch, aggregate per image/patient (ablate vs plain resize).

### Non-functional
- Train on GPU (Colab/Kaggle T4); inference on CPU. Target <= 2 s/image incl. Grad-CAM on CPU [Assumed].
- Reproducible: seeds, pinned deps, versioned manifests, logged configs.
- Privacy: de-identified data, no PHI in filenames/logs, HTTPS, uploads not stored by default.
- Safety banner on every output; model version recorded with every prediction.
- Stateless API, config-driven, unit tests per layer.

### Tech stack
Python 3.10+; TensorFlow/Keras (EfficientNetB0 via tf.keras.applications); custom Grad-CAM with tf.GradientTape;
OpenCV/Pillow/albumentations (preprocessing); scikit-learn (StratifiedGroupKFold, metrics); matplotlib/seaborn;
MLflow or W&B (tracking, optional); FastAPI + Uvicorn + Pydantic; SQLite for audit log; React + Vite (+ Recharts);
Docker + docker-compose; pytest; GitHub Actions.

## 3. Architecture / data flow
```
raw images + metadata
   -> L1 ingest/validate -> manifest_valid.csv
   -> patient-level split -> split_manifest.csv
   -> L2 preprocess (resize/denoise/normalize; augment on TRAIN only; optional tiling)
   -> L3 EfficientNetB0 (frozen head -> fine-tune) -> 4 softmax probs
        -> confidence + review flag (temperature-scaled)
        -> Grad-CAM heatmap/overlay
   -> L4 evaluation (test split once): metrics, calibration, ablations, cross-source checks
   -> L5 FastAPI: /predict /explain /health /model-info  -> audit log
   -> L6 React UI: upload, class + confidence, heatmap, review badge, disclaimer
```

## 4. Phases (each: Objective / Deliverables / Dependencies / Verification)
### Phase 1: Environment, scaffolding, ingestion  [CODE PROVIDED: src/data, tests/]
- Objective: reproducible repo and validated manifest.
- Deliverables: repo layout, requirements, configs/default.yaml, ingest.py, validate.py, split.py, audit.py, cli.py, tests, manifests, audit report.
- Verification: tests pass; zero patient overlap; all files load; per-split class counts reported; same seed gives same split; run on REAL data and review audit flags.

### Phase 2: Preprocessing and feature engineering
- Objective: deterministic, leak-free preprocessing; augmentation on train only.
- Deliverables: src/preprocessing/{transforms,augment,tiling,stain}.py; tf.data pipeline (cache/prefetch); visual-check notebook; configs for each option.
- Dependencies: Phase 1 manifests.
- Verification: output shape (224,224,3) and value range; augmentation absent from val/test; visual grids sane; unit tests per transform; flags for denoise on/off, tiling on/off, stain normalization on/off; if tiling is used, patches inherit the parent image's split.

### Phase 3: Core model
- Objective: EfficientNetB0 classifier + confidence + Grad-CAM.
- Deliverables: src/models/{build,train,confidence}.py, src/explain/gradcam.py, Colab/Kaggle training notebook, saved model + curves. Class weights / focal loss option.
- Dependencies: Phase 2.
- Verification: overfits a tiny subset; sane curves; probabilities sum to 1; Grad-CAM changes when weights are randomized and focuses on tissue (not borders); training reproducible with seed.

### Phase 4: Evaluation, optimization, benchmarking
- Objective: measure on the paper's metrics and build credible baselines.
- Deliverables: src/eval/metrics.py, calibration (ECE, reliability diagram, temperature scaling), review-threshold coverage/accuracy analysis, hyperparameter search, ablations (denoise, augmentation, frozen vs fine-tuned, class weighting, tiling vs resize, stain norm), cross-source tests, source-predictability test.
- Dependencies: Phase 3.
- Verification: test split used once for final numbers; >= 3 seeds with mean +/- std; results reported against provisional goals; limitations written down (proxy patient IDs, source shortcut).

### Phase 5: Backend API
- Deliverables: src/api/main.py (/predict, /explain, /health, /model-info), Pydantic schemas, file type/size limits, audit log (hashed id, model version, output, timestamp), model loaded once at startup.
- Verification: API tests for valid/corrupt/oversized/non-image uploads; latency benchmark; API output equals offline evaluation output.

### Phase 6: React frontend
- Deliverables: Vite app: upload, original vs heatmap view, probability bar chart, "Specialist review recommended" badge, permanent disclaimer, error states.
- Verification: manual walkthrough with test images; uncertain case triggers badge; bad upload shows error.

### Phase 7: End-to-end testing and deployment
- Deliverables: Dockerfiles, docker-compose (api, ui, db), CI workflow, smoke test, README, model card, API reference, security/privacy checklist.
- Verification: `docker compose up` on a clean machine completes a prediction; CI green; model card matches measured results.

## 5. Ambiguities and assumptions
| Gap | Assumption |
|---|---|
| Results/Conclusion empty | Self-defined provisional goals (section 0) |
| No datasets named | NDB-UFES + Rahman |
| Mixed modalities in one head | `modality` field; currently histopathology only |
| OPMD vs Dysplasia overlap; label source | Mapping in section 1; document it in the model card |
| "Uncertainty-aware" only a confidence score | Softmax + temperature scaling; MC-Dropout/ensembles optional |
| "Across datasets" undefined | Cross-source evaluation (FR-13) |
| Review threshold | Chosen on validation set (e.g. confidence < 0.70), coverage/accuracy trade-off reported |
| Noise removal method | Optional median / non-local-means, ablated |
| Normalization | EfficientNet preprocessing; also test [0,1] |
| Augmentation magnitudes | +/-20 deg rotation, h/v flips, 0.8-1.2 zoom |
| Training hyperparameters | Adam; LR 1e-3 head, 1e-5 to 1e-4 fine-tune; batch 32; <= 50 epochs, early stopping; cross-entropy + class weights; dropout 0.3-0.5 |
| Class imbalance | Class weights, macro-F1 as primary metric |
| Split mechanics | StratifiedGroupKFold(10): fold 0 test, fold 1 val; k-fold CV if data too small |
| Whole-image vs patch | Plain resize baseline vs tiling ablation (FR-14) |
| Grad-CAM details | `top_conv`, predicted class by default |
| No explainability metric | Qualitative review + randomization sanity check (+ optional deletion/insertion) |
| Ethics/regulatory | De-identified licensed data only; research-use model card |

## Known limitations (from Phase 1)
- Rahman has no patient IDs; groups are sequence+visual clusters (src/data/grouping.py), leakage protection unverified.
- Normal class comes only from Rahman; OPMD/Dysplasia only from NDB-UFES (source-shortcut risk).
- 30 images rejected: 28 identical files with conflicting Normal/OSCC labels, 2 same-label duplicates.
- Minority-class val/test sets are tiny (OPMD ~6-8, Dysplasia ~8-10 images): use grouped cross-validation in Phase 4 and report per-source metrics.
- Tiles/patches (Phase 2) must inherit the parent image's group and split.