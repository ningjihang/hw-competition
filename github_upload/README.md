# Huawei Contest Workspace

This directory is the cleaned GitHub-ready version of the project.

## Structure

- `docs/`
  - Problem statement and runtime environment PDFs.
- `task1_ai/`
  - `code/`: AI prediction scripts.
  - `results/`: generated prediction files and validation summaries.
  - `packages/`: ready-to-submit zip packages for each AI model.
- `task2_schedule/`
  - `code/`: scheduling solver.
  - `examples/`: official open scheduling examples.
  - `packages/`: ready-to-submit scheduling zip package.

## Task 1 AI models

- `LGBM`
  - Code entry: `task1_ai/code/baseline_submit.py`
  - Result file: `task1_ai/results/lgbm_results.csv`
  - Package: `task1_ai/packages/lgbm_submission.zip`
- `LSTM`
  - Code entry: `task1_ai/code/lstm_submit.py`
  - Result file: `task1_ai/results/lstm_results.csv`
  - Package: `task1_ai/packages/lstm_ai_only_submission.zip`
- `Transformer`
  - Code entry: `task1_ai/code/transformer_submit.py`
  - Result file: `task1_ai/results/transformer_results.csv`
  - Package: `task1_ai/packages/transformer_ai_only_submission.zip`

## Task 2 schedule

- Code entry: `task2_schedule/code/main.py`
- Package: `task2_schedule/packages/schedule_only_submission.zip`
