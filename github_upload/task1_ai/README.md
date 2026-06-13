# Task 1 AI Models

This folder contains three model variants for the AI traffic prediction task.

## Models

### LGBM
- Script: `code/baseline_submit.py`
- Validation summary:
  - `all_features score=0.608905`
  - `naive_yesterday score=0.649541`
- Output file: `results/lgbm_results.csv`
- Submission package: `packages/lgbm_submission.zip`

### LSTM
- Script: `code/lstm_submit.py`
- Validation summary:
  - `lstm_seq2seq score=0.756654`
  - `row_mape_mean=0.248350`
- Output file: `results/lstm_results.csv`
- Submission package: `packages/lstm_ai_only_submission.zip`

### Transformer
- Script: `code/transformer_submit.py`
- Validation summary:
  - `transformer_seq2seq score=0.761196`
  - `row_mape_mean=0.246588`
- Output file: `results/transformer_results.csv`
- Submission package: `packages/transformer_ai_only_submission.zip`

## Recommended AI package

If only one Task 1 package is needed, the current best local validation result is:

- `packages/transformer_ai_only_submission.zip`
