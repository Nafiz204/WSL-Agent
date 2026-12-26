"""
react_agent.py — Autonomous Local LLM ReAct Agent Controller
CSE 445: Machine Learning — Assignment #3 (Problem #2)

Features:
  - Cyclic ReAct loop: Thought -> Action -> Action Input -> Observation -> Final Answer
  - Local Ollama REST API inference (no external APIs)
  - Self-healing error recovery for malformed JSON, unknown tools, bad parameters,
    dimension/shape mismatches, and NaN loss
  - Execution tracing & per-step LLM latency logging to logs/
"""

import json
import os
import re
import time
from datetime import datetime
import requests

from ml_tools import AVAILABLE_TOOLS

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
MODEL_NAME = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")

SYSTEM_PROMPT = """You are an expert Autonomous Machine Learning Assistant.
You solve machine learning problems step-by-step by reasoning and invoking Python tools.

Available tools:
1. load_dataset_summary(dataset_name: str)
   - Datasets: "iris", "wine", "breast_cancer"
2. train_sklearn_model(dataset_name: str, model_type: str, test_size: float = 0.2, cv_folds: int = 5)
   - model_type: "decision_tree", "logistic_regression", "random_forest", "svc"
3. train_pytorch_mlp(dataset_name: str, hidden_dim: int = 32, epochs: int = 50, lr: float = 0.01)
4. tune_hyperparameters(dataset_name: str, model_type: str = "svc", search_method: str = "grid", cv_folds: int = 5, n_iter: int = 10)
   - model_type: "svc", "decision_tree" | search_method: "grid", "randomized"
5. feature_engineering_pipeline(dataset_name: str, method: str = "pca", n_components: int = 2, direction: str = "forward", classifier: str = "logistic_regression", cv_folds: int = 5)
   - method: "pca", "sfs" | direction: "forward", "backward"
6. train_regularized_pytorch_mlp(dataset_name: str, hidden_dims: list = [64, 32], dropout: float = 0.25, epochs: int = 80, lr: float = 0.01, scheduler_type: str = "step", weight_decay: float = 0.0001)
   - scheduler_type: "step", "plateau", "none"

STRICT OUTPUT FORMAT when calling a tool:
Output EXACTLY ONE tool call per response, then STOP immediately:
Thought: Describe your reasoning about what to do next.
Action: tool_name
Action Input: {"param_name": "value"}

RULES:
- NEVER put parentheses or arguments on the Action line (put all arguments in Action Input JSON).
- NEVER invent, guess, or simulate Observation outputs or metric numbers.
- Call only ONE tool per turn and wait for the real Observation before continuing.

When a tool Observation contains an "error" field:
- Carefully read the error message and hint.
- In your next Thought, explain what went wrong and how you will fix the arguments.
- Retry the tool with corrected JSON arguments.

When you have received ALL real Observations needed to answer the query, respond with:
Thought: I have gathered all necessary experimental data.
Final Answer: Your comprehensive analytical response using ONLY numbers from the Observations above.

Begin!
"""


def query_local_llm(prompt: str, temperature: float = 0.1, timeout: int = 180) -> dict:
    """Query the local Ollama server and return response text plus latency metrics."""
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": 600,
            "num_ctx": 4096,
            "stop": ["Observation:"],
        },
    }
    last_err = None
    for attempt in range(1, 3):
        t0 = time.perf_counter()
        try:
            response = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
            elapsed_sec = time.perf_counter() - t0
            if response.status_code != 200:
                raise RuntimeError(f"Ollama HTTP {response.status_code}: {response.text}")
            data = response.json()
            eval_count = data.get("eval_count", 0)
            eval_duration_ns = data.get("eval_duration", 0)
            tokens_per_sec = (
                round(eval_count / (eval_duration_ns / 1e9), 2) if eval_duration_ns > 0 else 0.0
            )
            return {
                "text": data.get("response", "").strip(),
                "latency_sec": round(elapsed_sec, 3),
                "eval_tokens": eval_count,
                "tokens_per_sec": tokens_per_sec,
            }
        except requests.exceptions.Timeout as e:
            last_err = e
            print(f"[Warning] Ollama timeout on attempt {attempt}/2, retrying...")
    raise last_err


def _extract_json_object(raw_text: str):
    """Extract the first balanced JSON object from Action Input text."""
    match = re.search(r"Action Input:\s*(\{.*)", raw_text, re.DOTALL)
    if not match:
        return None, "Missing 'Action Input:' JSON object."

    snippet = match.group(1).strip()
    depth = 0
    end_idx = -1
    for i, ch in enumerate(snippet):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end_idx = i
                break

    if end_idx == -1:
        return None, "Unbalanced braces in Action Input JSON."

    json_str = snippet[: end_idx + 1]
    try:
        parsed = json.loads(json_str)
        if not isinstance(parsed, dict):
            return None, "Action Input JSON must be an object/dictionary."
        return parsed, None
    except json.JSONDecodeError as e:
        return None, f"Invalid JSON in Action Input ({e.msg}). Use double quotes and valid JSON."


def run_agent_loop(
    user_query: str,
    max_iterations: int = 12,
    log_path: str = None,
    verbose: bool = True,
    min_tool_calls: int = 0,
) -> dict:
    """
    Execute the ReAct agent loop for a user query with self-healing error recovery.
    Optionally writes a full execution log (including latency stats) to log_path.
    """
    prompt = f"{SYSTEM_PROMPT}\nUser Query: {user_query}\n"
    trace = {
        "timestamp": datetime.now().isoformat(),
        "model": MODEL_NAME,
        "ollama_url": OLLAMA_URL,
        "user_query": user_query,
        "steps": [],
        "total_llm_latency_sec": 0.0,
        "total_tokens": 0,
        "recoveries": 0,
        "completed": False,
        "final_answer": "",
    }

    log_lines = [
        "=" * 72,
        f"TIMESTAMP : {trace['timestamp']}",
        f"MODEL     : {MODEL_NAME}",
        f"QUERY     : {user_query}",
        "=" * 72,
    ]

    if verbose:
        print("\n".join(log_lines))

    for step in range(1, max_iterations + 1):
        step_header = f"\n--- Step {step} ---"
        log_lines.append(step_header)
        if verbose:
            print(step_header)

        llm_res = query_local_llm(prompt)
        llm_output = llm_res["text"]
        trace["total_llm_latency_sec"] = round(
            trace["total_llm_latency_sec"] + llm_res["latency_sec"], 3
        )
        trace["total_tokens"] += llm_res["eval_tokens"]

        latency_line = (
            f"[LLM Latency: {llm_res['latency_sec']}s | "
            f"Tokens: {llm_res['eval_tokens']} | "
            f"Speed: {llm_res['tokens_per_sec']} tok/s]"
        )
        log_lines.append(latency_line)
        log_lines.append(llm_output)
        if verbose:
            print(latency_line)
            print(llm_output)

        prompt += f"\n{llm_output}"

        step_record = {
            "step": step,
            "latency_sec": llm_res["latency_sec"],
            "eval_tokens": llm_res["eval_tokens"],
            "tokens_per_sec": llm_res["tokens_per_sec"],
            "llm_output": llm_output,
            "tool": None,
            "args": None,
            "observation": None,
            "had_error": False,
        }

        # Check for Final Answer (explicit marker, or 3B model phrasing without Action:)
        completed_tool_calls = sum(1 for s in trace["steps"] if s["tool"] is not None)
        has_action = bool(re.search(r"Action:\s*[a-zA-Z0-9_]+", llm_output))
        implicit_final = (
            not has_action
            and "i have gathered all necessary experimental data" in llm_output.lower()
            and len(llm_output) > 120
        )
        if "Final Answer:" in llm_output or implicit_final:
            if completed_tool_calls < min_tool_calls:
                remaining = min_tool_calls - completed_tool_calls
                observation = (
                    f'Observation: {{"error": "Premature Final Answer rejected. '
                    f'Only {completed_tool_calls} tool call(s) executed so far; at least '
                    f'{min_tool_calls} required ({remaining} remaining). '
                    f'Do NOT invent numbers. Call the next missing tool now."}}'
                )
                step_record["had_error"] = True
                trace["recoveries"] += 1
                step_record["observation"] = observation
                trace["steps"].append(step_record)
                log_lines.append(observation)
                if verbose:
                    print(observation)
                prompt += f"\n{observation}\n"
                continue
            if "Final Answer:" in llm_output:
                final_part = llm_output.split("Final Answer:", 1)[1].strip()
            else:
                final_part = llm_output.strip()
            trace["completed"] = True
            trace["final_answer"] = final_part
            trace["steps"].append(step_record)
            done_msg = "\n>>> Task Completed Successfully!"
            log_lines.append(done_msg)
            if verbose:
                print(done_msg)
            break

        # Parse Action and Action Input
        action_match = re.search(r"Action:\s*([a-zA-Z0-9_]+)", llm_output)
        if not action_match:
            observation = (
                'Observation: {"error": "No Action found. Respond using '
                'Thought / Action / Action Input, or provide Final Answer."}'
            )
            step_record["had_error"] = True
            trace["recoveries"] += 1
        else:
            tool_name = action_match.group(1).strip()
            step_record["tool"] = tool_name

            if tool_name not in AVAILABLE_TOOLS:
                observation = (
                    f'Observation: {{"error": "Unknown tool \'{tool_name}\'.", '
                    f'"hint": "Available tools: {list(AVAILABLE_TOOLS.keys())}"}}'
                )
                step_record["had_error"] = True
                trace["recoveries"] += 1
            else:
                kwargs, parse_err = _extract_json_object(llm_output)
                if parse_err:
                    observation = f'Observation: {{"error": "{parse_err}"}}'
                    step_record["had_error"] = True
                    trace["recoveries"] += 1
                else:
                    step_record["args"] = kwargs
                    try:
                        tool_res = AVAILABLE_TOOLS[tool_name](**kwargs)
                        observation = f"Observation: {tool_res}"
                        # Detect soft errors returned inside JSON
                        try:
                            parsed_res = json.loads(tool_res)
                            if isinstance(parsed_res, dict) and "error" in parsed_res:
                                step_record["had_error"] = True
                                trace["recoveries"] += 1
                        except json.JSONDecodeError:
                            pass
                    except TypeError as e:
                        observation = (
                            f'Observation: {{"error": "Invalid arguments for {tool_name}: {str(e)}", '
                            f'"hint": "Check parameter names and types in the system prompt."}}'
                        )
                        step_record["had_error"] = True
                        trace["recoveries"] += 1
                    except Exception as e:
                        observation = (
                            f'Observation: {{"error": "Tool execution error: {str(e)}"}}'
                        )
                        step_record["had_error"] = True
                        trace["recoveries"] += 1

        step_record["observation"] = observation
        trace["steps"].append(step_record)
        log_lines.append(observation)
        if verbose:
            print(observation)
        prompt += f"\n{observation}\n"

    summary = (
        f"\n[Summary] Completed={trace['completed']} | Steps={len(trace['steps'])} | "
        f"Error/Recovery Events={trace['recoveries']} | "
        f"Total LLM Time={trace['total_llm_latency_sec']}s | "
        f"Total Tokens={trace['total_tokens']}\n"
    )
    log_lines.append(summary)
    if verbose:
        print(summary)

    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("\n".join(log_lines))
        json_path = os.path.splitext(log_path)[0] + ".json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(trace, f, indent=2)

    return trace


if __name__ == "__main__":
    default_task = (
        "Analyze the breast_cancer dataset using load_dataset_summary, "
        "train a random_forest model and a baseline PyTorch MLP on it, "
        "compare their accuracies, and recommend the best model for clinical screening."
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_agent_loop(
        default_task,
        log_path=os.path.join("logs", f"single_run_{timestamp}.log"),
    )
