# Autonomous Local LLM ML Agent (CSE 445 Assignment #3 — Problem #2)

A fully local, privacy-preserving ReAct agent built in Python and powered by **Ollama** (`llama3.2:3b`) running inside **Windows Subsystem for Linux (WSL2)**.

## Project Structure

- `ml_tools.py` — Baseline tools (`load_dataset_summary`, `train_sklearn_model`, `train_pytorch_mlp`) plus Task 2.2 expanded tools:
  - `tune_hyperparameters` (`GridSearchCV` / `RandomizedSearchCV` for Kernel `SVC` and `DecisionTreeClassifier`)
  - `feature_engineering_pipeline` (`PCA` and `SequentialFeatureSelector`)
  - `train_regularized_pytorch_mlp` (`BatchNorm1d`, `Dropout`, weight decay, `StepLR` / `ReduceLROnPlateau`, NaN guard)
- `react_agent.py` — Custom `Thought → Action → Action Input → Observation → Final Answer` controller with self-healing error recovery and per-step latency logging.
- `benchmark_runner.py` — Runs 3 multi-step agent traces (baseline comparison, self-healing recovery, and 3-algorithm × 2-dataset cross-validation benchmark) and writes logs to `logs/`.
- `requirements.txt` — Python dependencies.
- `WSL2_SETUP_GUIDE.md` — Step-by-step instructions to install WSL2, Ollama, Python venv, and run the agent.

## Quick Start (inside WSL2 Ubuntu)

```bash
cd ~/cse445_agent
source venv/bin/activate
ollama serve &
ollama pull llama3.2:3b
python benchmark_runner.py
```

See [WSL2_SETUP_GUIDE.md](WSL2_SETUP_GUIDE.md) for the complete walkthrough.
