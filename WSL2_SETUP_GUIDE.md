# Step-by-Step Guide: Running the Problem #2 Agent in WSL2

Follow these steps in order on your Windows machine.

---

## Step 1: Install WSL2 + Ubuntu 22.04 (Windows PowerShell as Administrator)

1. Press `Win`, type **PowerShell**, right-click **Windows PowerShell**, and select **Run as administrator**.
2. Run:
   ```powershell
   wsl --install -d Ubuntu-22.04
   ```
3. **Restart your computer** when prompted.
4. After rebooting, Ubuntu will open automatically (or launch **Ubuntu 22.04** from the Start Menu).
5. Create a Linux username and password when prompted.

Verify WSL2 is installed (back in PowerShell):
```powershell
wsl --list --verbose
```
You should see `Ubuntu-22.04` with `VERSION 2`.

---

## Step 2: Copy the Project into WSL2

Open your **Ubuntu 22.04** terminal and copy the `problem2_agent` folder from Windows into your Linux home directory (faster I/O than running directly from `/mnt/d`):

```bash
mkdir -p ~/cse445_agent
cp -r "/mnt/d/Muiltimedia/NSU-Canvas/C.S.E/CSE 445 Machine Learning/CSE 445 Assignment #3/problem2_agent/"* ~/cse445_agent/
cd ~/cse445_agent
ls -la
```

---

## Step 3: Set Up Python Virtual Environment & Packages

Inside **Ubuntu 22.04**:

```bash
sudo apt update && sudo apt install -y python3-venv python3-pip curl git
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
```

Because your PC has an Intel i5-13500 (no NVIDIA GPU detected), install **CPU-only PyTorch** first, then the remaining libraries:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Quick check that all tools import and run cleanly (no Ollama needed yet):

```bash
python -c "import ml_tools; print(ml_tools.load_dataset_summary('iris')); print(ml_tools.tune_hyperparameters('wine', 'svc', 'randomized', cv_folds=3, n_iter=6)); print(ml_tools.feature_engineering_pipeline('breast_cancer', 'pca', n_components=5)); print(ml_tools.train_regularized_pytorch_mlp('wine', epochs=30))"
```

---

## Step 4: Install & Start Ollama with `llama3.2:3b`

Inside **Ubuntu 22.04**:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Start the Ollama server in the background (or in a separate Ubuntu terminal tab):

```bash
ollama serve > /tmp/ollama.log 2>&1 &
sleep 3
```

Pull the quantized local model (~2 GB download):

```bash
ollama pull llama3.2:3b
```

Verify the server responds on port `11434`:

```bash
curl http://127.0.0.1:11434/api/tags
```

*(Optional)* If you want to test a faster/smaller model, you can override it without editing code:
```bash
export OLLAMA_MODEL="llama3.2:3b"
```

---

## Step 5: Run a Single ReAct Agent Task

With `venv` activated and Ollama running:

```bash
cd ~/cse445_agent
source venv/bin/activate
python react_agent.py
```

This runs the baseline `breast_cancer` task and saves the trace to `logs/single_run_<timestamp>.log` and `.json`.

---

## Step 6: Run the Full 3-Trace Benchmark Suite

```bash
python benchmark_runner.py
```

This executes all 3 required traces:
1. `logs/trace1_baseline_breast_cancer.log` — Baseline analysis + Random Forest vs. PyTorch MLP
2. `logs/trace2_self_healing_recovery.log` — Self-healing recovery from invalid PCA `n_components` and unsafe PyTorch `lr`
3. `logs/trace3_benchmark_3algos_2datasets.log` — 3 algorithms (`logistic_regression`, `random_forest`, `svc`) × 2 datasets (`wine`, `breast_cancer`) with 5-fold cross-validation and a Markdown summary table

It also prints a **Markdown latency table** at the end and writes `logs/benchmark_summary_<timestamp>.json` for your 3–5 page technical report.

---

## Step 7: Copy Logs Back to Windows & Push to GitHub

Copy the generated `logs/` back to your Windows assignment folder:

```bash
cp -r ~/cse445_agent/logs "/mnt/d/Muiltimedia/NSU-Canvas/C.S.E/CSE 445 Machine Learning/CSE 445 Assignment #3/problem2_agent/"
```

To push to GitHub from WSL2:

```bash
cd ~/cse445_agent
git init
git add ml_tools.py react_agent.py benchmark_runner.py requirements.txt README.md WSL2_SETUP_GUIDE.md logs/
git commit -m "CSE 445 Assignment 3 Problem 2: Autonomous Local LLM ML Agent"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO_NAME>.git
git push -u origin main
```

---

## Troubleshooting

- **`Connection refused` to `127.0.0.1:11434`**: Ollama isn't running. Run `ollama serve > /tmp/ollama.log 2>&1 &` and check `/tmp/ollama.log`.
- **Slow inference on CPU**: Normal for a 3B LLM on CPU (~5–15 tok/s on i5-13500). Each multi-step trace can take 1–4 minutes.
- **Stop Ollama when finished**: `pkill ollama`
- **Out of sync files after editing in Windows**: Re-run the `cp -r ...` command from Step 2.
