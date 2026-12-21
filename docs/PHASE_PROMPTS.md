# Phase prompts for GitHub Copilot Chat (Agent mode)

Paste ONE prompt at a time. Wait for it to finish, check the verification list yourself,
then paste the next. If something fails, ask Copilot to fix only that phase.

---
## Phase 1 (code already provided: finish by running on real data)
```
Read docs/REQUIREMENTS.md and .github/copilot-instructions.md.
Phase 1 code already exists in src/data and tests/. Do NOT rewrite it.
Task: help me run it on the real datasets.
1. Run: pytest -q  and show the result.
2. After I place data in data/raw/ndb_ufes and data/raw/rahman_oral_histo, run:
   python -m src.data.cli inspect
   Show the full output. Do NOT guess column names or label text.
3. Propose minimal edits to configs/default.yaml (cols, label_rules, patient_regex) based on what inspect shows.
4. Run: python -m src.data.cli run  and summarize reports/phase1/audit.json and the flags.
Stop and wait for "Phase 1 approved".
```

---
## Phase 2: Preprocessing
```
Read docs/REQUIREMENTS.md and .github/copilot-instructions.md. Phase 1 is approved.
Execute ONLY Phase 2: Preprocessing and feature engineering.
Build: src/preprocessing/transforms.py (resize 224x224, optional denoise: none/median/nlm, normalization options
efficientnet|zero_one), augment.py (rotation, flip, zoom; configurable ranges; TRAIN ONLY), tiling.py (optional
tiling of large images into patches that inherit the parent's split; aggregation helper for per-image prediction),
stain.py (optional stain normalization, e.g. Macenko), and a tf.data pipeline builder reading data/manifests/split_manifest.csv
with cache/prefetch. Add configs/preprocess.yaml and notebooks/visual_check.ipynb (before/after grids).
Write pytest tests for each transform and for "no augmentation in val/test" and "patches never cross splits".
Run tests and report against the Phase 2 verification criteria in docs/REQUIREMENTS.md. Stop and wait for "Phase 2 approved".
```

---
## Phase 3: Model, confidence, Grad-CAM
```
Read docs/REQUIREMENTS.md and .github/copilot-instructions.md. Phase 2 is approved.
Execute ONLY Phase 3.
Build: src/models/build.py (EfficientNetB0 ImageNet backbone, global pooling, dropout, Dense head, 4-way softmax),
src/models/train.py (stage A frozen backbone; stage B unfreeze top N blocks with low LR; early stopping, LR schedule,
checkpointing; class weights and optional focal loss; all values from configs/train.yaml; seeds),
src/models/confidence.py (max-prob confidence, entropy, review-flag threshold, temperature scaling fitted on validation only),
src/explain/gradcam.py (tf.GradientTape on the last conv layer top_conv; heatmap + overlay; target class selectable).
Provide scripts/train.py and a Colab/Kaggle notebook notebooks/train_colab.ipynb that clones the repo, mounts data, trains, and saves artifacts.
CPU tests with tiny synthetic data: shapes, probs sum to 1, overfit a tiny subset, Grad-CAM output shape, Grad-CAM changes when weights are randomized.
Run the CPU tests and report. Stop and wait for "Phase 3 approved".
```

---
## Phase 4: Evaluation and ablations
```
Read docs/REQUIREMENTS.md and .github/copilot-instructions.md. Phase 3 is approved and I have a trained model.
Execute ONLY Phase 4.
Build src/eval/metrics.py (accuracy, per-class and macro precision/recall/F1, OvR specificity, OvR ROC-AUC, confusion matrix),
calibration (ECE, reliability diagram, before/after temperature scaling), review-threshold analysis (coverage vs accuracy),
ablation runner (denoise, augmentation, frozen vs fine-tuned, class weighting, tiling vs resize, stain normalization),
multi-seed runner (>= 3 seeds, mean +/- std), cross-source evaluation, and a source-predictability test (can a classifier
predict Rahman vs NDB-UFES from OSCC images?). Use the TEST split only for the final report; tune on validation.
Output reports/phase4/ with tables and plots and a short limitations section (proxy patient ids, source shortcut, small data).
Run on the saved model/predictions and report. Stop and wait for "Phase 4 approved".
```

---
## Phase 5: Backend API
```
Read docs/REQUIREMENTS.md and .github/copilot-instructions.md. Phase 4 is approved.
Execute ONLY Phase 5.
Build src/api/main.py with FastAPI: POST /predict (class, 4 probabilities, confidence, review_flag, model_version),
POST /explain (or ?explain=true) returning the Grad-CAM overlay as base64 PNG, GET /health, GET /model-info.
Pydantic schemas, file type and size limits, error model, model loaded once at startup, audit log (hashed image id, model
version, output, timestamp, no PHI) in SQLite, CORS config for the React dev server, disclaimer text in every response.
Tests: valid, corrupt, oversized, non-image uploads; API output equals offline output on the same image; latency benchmark on CPU.
Run tests and report. Stop and wait for "Phase 5 approved".
```

---
## Phase 6: React frontend
```
Read docs/REQUIREMENTS.md and .github/copilot-instructions.md. Phase 5 is approved.
Execute ONLY Phase 6.
Create frontend/ with Vite + React: image upload (drag and drop), call /predict and /explain, show original vs Grad-CAM overlay
side by side, per-class probability bar chart (Recharts), predicted class and confidence, a clear "Specialist review recommended"
badge when review_flag is true, a permanent "screening aid, not a diagnosis" banner, loading and error states, API base URL from env.
Add component tests (Vitest + React Testing Library) and a short manual test checklist. Run tests and report.
Stop and wait for "Phase 6 approved".
```

---
## Phase 7: End-to-end and deployment
```
Read docs/REQUIREMENTS.md and .github/copilot-instructions.md. Phase 6 is approved.
Execute ONLY Phase 7.
Create Dockerfiles (api, frontend) and docker-compose.yml, a GitHub Actions CI workflow (lint + pytest + frontend tests),
scripts/smoke_test.sh that boots the stack and runs one prediction, README (setup, training on Colab/Kaggle, running the app),
MODEL_CARD.md (data, label mapping, metrics from Phase 4, limitations, intended use, not-for-diagnosis statement),
API reference, and a security/privacy checklist.
Verify with docker compose up and the smoke test. Report. Stop.
```
