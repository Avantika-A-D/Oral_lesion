# How the pieces fit
1. Open this folder in VS Code. Commit it to a GitHub repo.
2. Copilot auto-reads .github/copilot-instructions.md. docs/REQUIREMENTS.md is the plan.
3. Run phases in order with docs/PHASE_PROMPTS.md (Copilot Chat, Agent mode).
4. After each phase: run the tests yourself, read the summary, then type "Phase N approved" in the chat.
5. GPU work (Phases 3-4) runs in Colab/Kaggle: clone the repo, mount data, run the notebook, download artifacts.
