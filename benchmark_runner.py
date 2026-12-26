"""
benchmark_runner.py — Automated Multi-Trace Benchmark Suite
CSE 445: Machine Learning — Assignment #3 (Problem #2, Task 2.3)

Runs 3 multi-step agent traces and saves execution logs + a latency summary:
  Trace 1: Baseline Analysis (breast_cancer: Random Forest vs. PyTorch MLP)
  Trace 2: Self-Healing Error Recovery (invalid hyperparameter + PCA n_components recovery)
  Trace 3: Benchmark Comparison (3 algorithms across 2 datasets with CV + Markdown table)
"""

import json
import os
from datetime import datetime
from react_agent import MODEL_NAME, run_agent_loop

LOGS_DIR = "logs"

TRACES = [
    {
        "name": "trace1_baseline_breast_cancer",
        "max_iterations": 8,
        "min_tool_calls": 3,
        "query": (
            "Analyze the breast_cancer dataset using load_dataset_summary. "
            "Then train a random_forest using train_sklearn_model and a baseline PyTorch MLP "
            "using train_pytorch_mlp on breast_cancer. Compare their test accuracies and "
            "recommend the better model for clinical screening."
        ),
    },
    {
        "name": "trace2_self_healing_recovery",
        "max_iterations": 12,
        "min_tool_calls": 4,
        "query": (
            "First attempt to run feature_engineering_pipeline on the 'iris' dataset with "
            "method='pca' and n_components=10. If an error occurs, diagnose why it failed "
            "and retry with a valid n_components=2. Also attempt train_regularized_pytorch_mlp "
            "on 'wine' with lr=5.0, then if it reports an error/NaN risk, retry with lr=0.005 "
            "and dropout=0.25. Summarize both recoveries and the final accuracies."
        ),
    },
    {
        "name": "trace3_benchmark_3algos_2datasets",
        "max_iterations": 16,
        "min_tool_calls": 6,
        "query": (
            "Evaluate 3 algorithms ('logistic_regression', 'random_forest', and 'svc') across "
            "2 datasets ('wine' and 'breast_cancer') using train_sklearn_model with cv_folds=5. "
            "Call train_sklearn_model ONE AT A TIME for all 6 (dataset, algorithm) combinations. "
            "In your Final Answer, present a clean Markdown summary table containing Dataset, "
            "Algorithm, Test Accuracy, CV Mean Accuracy, and CV Std using ONLY the real tool "
            "Observations, followed by a brief statistical comparison of variance and generalization."
        ),
    },
]


def main():
    os.makedirs(LOGS_DIR, exist_ok=True)
    summary_records = []

    print("=" * 72)
    print(f"Starting Problem #2 Benchmark Suite | Model: {MODEL_NAME}")
    print("=" * 72)

    for trace_cfg in TRACES:
        log_file = os.path.join(LOGS_DIR, f"{trace_cfg['name']}.log")
        print(f"\n>>> Running {trace_cfg['name']} -> {log_file}")
        result = run_agent_loop(
            user_query=trace_cfg["query"],
            max_iterations=trace_cfg["max_iterations"],
            log_path=log_file,
            verbose=True,
            min_tool_calls=trace_cfg.get("min_tool_calls", 0),
        )
        avg_step_latency = (
            round(result["total_llm_latency_sec"] / len(result["steps"]), 3)
            if result["steps"]
            else 0.0
        )
        summary_records.append(
            {
                "trace": trace_cfg["name"],
                "completed": result["completed"],
                "steps": len(result["steps"]),
                "recoveries": result["recoveries"],
                "total_llm_latency_sec": result["total_llm_latency_sec"],
                "avg_step_latency_sec": avg_step_latency,
                "total_tokens": result["total_tokens"],
            }
        )

    summary_path = os.path.join(LOGS_DIR, f"benchmark_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_records, f, indent=2)

    # Print Markdown latency table for the technical report
    print("\n" + "=" * 72)
    print("BENCHMARK SUMMARY (copy into Technical Report)")
    print("=" * 72)
    print("| Trace | Completed | Steps | Recoveries | Total LLM Time (s) | Avg Step (s) | Tokens |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in summary_records:
        print(
            f"| {r['trace']} | {r['completed']} | {r['steps']} | {r['recoveries']} | "
            f"{r['total_llm_latency_sec']} | {r['avg_step_latency_sec']} | {r['total_tokens']} |"
        )
    print(f"\nSaved summary JSON to: {summary_path}")


if __name__ == "__main__":
    main()
