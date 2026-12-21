# Copilot working rules for this repository

Source of truth: `docs/REQUIREMENTS.md`. Phase prompts: `docs/PHASE_PROMPTS.md`.

1. Work on ONE phase at a time. Never start the next phase until the user writes "Phase N approved".
2. Each phase must produce every deliverable listed for it in docs/REQUIREMENTS.md and pass its verification criteria. Report results against each criterion, with command output.
3. Do not modify code from an earlier phase without asking first. If a change is needed, propose it and wait.
4. Write pytest tests for every module. Run them. Do not claim something works without running it.
5. Stack is fixed: Python 3.10+, TensorFlow/Keras, scikit-learn, FastAPI, React (Vite). No framework swaps.
6. Config-driven: hyperparameters live in configs/*.yaml, never hard-coded. Fixed seeds. Pinned versions.
7. Never put train/val/test data through the same fitted transform unless the transform is fitted on train only. Augmentation is TRAIN ONLY.
8. The test split is used once, for final reporting in Phase 4. Tune on validation only.
9. Training and heavy experiments run on Colab/Kaggle GPU. Write scripts/notebooks that run there; keep local code CPU-testable with tiny synthetic data.
10. Never invent dataset facts, column names, or results. If unknown, print what you see and ask.
11. Medical safety: every user-facing output states "screening aid, not a diagnosis". No PHI in logs or filenames.
12. Stop at the end of each phase with a short summary: files created, tests run, open issues.
