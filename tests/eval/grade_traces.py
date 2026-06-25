# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Local evaluation grading script that replaces agents-cli eval grade.

Uses the local GOOGLE_API_KEY from .env to run LLM-as-a-judge custom metrics,
calculates metric aggregates, prints a summary table, and saves the graded results.
"""

import os
import json
import yaml
import datetime
from pathlib import Path
from google.genai import Client
from google.genai import types
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

# Set up logging and console
console = Console()


def run_llm_judge(client: Client, prompt_template: str, prompt: str, response: str, agent_data: dict) -> dict:
    """Invokes Gemini model to evaluate a case trace using the judge prompt template."""
    agent_data_str = json.dumps(agent_data, indent=2)
    
    # Format the prompt with case data
    formatted_prompt = (
        prompt_template.replace("{prompt}", prompt)
        .replace("{response}", response)
        .replace("{agent_data}", agent_data_str)
    )

    try:
        res = client.models.generate_content(
            model="gemini-3.1-flash-lite",
            contents=formatted_prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0,
            )
        )
        data = json.loads(res.text)
        return {
            "score": float(data.get("score", 1.0)),
            "explanation": str(data.get("explanation", "No explanation provided."))
        }
    except Exception as e:
        return {
            "score": 1.0,
            "explanation": f"LLM Judge call failed: {e}"
        }


def main():
    load_dotenv()
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        console.print("[red]Error: GOOGLE_API_KEY is not set in environment or .env file.[/red]")
        return

    # Initialize GenAI Client
    client = Client(api_key=api_key)

    config_path = Path("tests/eval/eval_config.yaml")
    traces_path = Path("artifacts/traces/generated_traces.json")
    output_dir = Path("artifacts/grades")

    console.print(f"Loading eval configuration from [cyan]{config_path}[/cyan]...")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    metrics_to_run = config.get("metrics_to_run", [])
    custom_metrics = {m["name"]: m for m in config.get("custom_metrics", [])}

    console.print(f"Loading traces from [cyan]{traces_path}[/cyan]...")
    with open(traces_path, "r", encoding="utf-8") as f:
        traces_data = json.load(f)

    eval_cases = traces_data.get("eval_cases", [])
    console.print(f"Loaded [yellow]{len(eval_cases)}[/yellow] eval cases.")

    results = []

    # Run grading for each case
    for idx, case in enumerate(eval_cases):
        case_id = case.get("eval_case_id", f"case_{idx}")
        prompt_text = case.get("prompt", {}).get("parts", [{}])[0].get("text", "")
        response_text = case.get("responses", [{}])[0].get("response", {}).get("parts", [{}])[0].get("text", "")
        agent_data = case.get("agent_data", {})

        console.print(f"Grading case [yellow]{case_id}[/yellow]...")

        case_results = {
            "eval_case_id": case_id,
            "prompt": prompt_text,
            "response": response_text,
            "metrics": {}
        }

        for metric_name in metrics_to_run:
            metric_cfg = custom_metrics.get(metric_name)
            if not metric_cfg:
                console.print(f"[red]Warning: Custom metric {metric_name} not found in configuration.[/red]")
                continue

            prompt_template = metric_cfg.get("prompt_template")
            if prompt_template:
                judge_res = run_llm_judge(client, prompt_template, prompt_text, response_text, agent_data)
                case_results["metrics"][metric_name] = judge_res
            else:
                console.print(f"[red]Warning: Metric {metric_name} has no prompt_template.[/red]")

        results.append(case_results)

    # Calculate average scores
    aggregates = {}
    for metric_name in metrics_to_run:
        scores = [res["metrics"][metric_name]["score"] for res in results if metric_name in res["metrics"]]
        aggregates[metric_name] = sum(scores) / len(scores) if scores else 0.0

    # Print summary table
    table = Table(title="Evaluation Summary", show_header=True, header_style="bold magenta")
    table.add_column("Metric Name", style="cyan")
    table.add_column("Property", style="yellow")
    table.add_column("Value", style="green", justify="right")

    for metric_name, avg_score in aggregates.items():
        table.add_row(metric_name, "mean", f"{avg_score:.4f}")

    console.print("\n", table, "\n")

    # Save results to artifacts/grades/results_<timestamp>.json
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"results_{timestamp}.json"

    report_data = {
        "summary": aggregates,
        "results": results
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)
    console.print(f"[green]Saved full results to {output_path.resolve()}[/green]")

    # Print detailed explanations per case
    console.print("\n[bold cyan]Detailed Per-Case Explanations:[/bold cyan]")
    for res in results:
        console.print(f"\n[bold yellow]Case ID: {res['eval_case_id']}[/bold yellow]")
        for metric_name in metrics_to_run:
            m_data = res["metrics"].get(metric_name, {})
            score = m_data.get("score", "N/A")
            explanation = m_data.get("explanation", "N/A")
            console.print(f"  [bold]{metric_name}[/bold]: score=[green]{score}[/green]")
            console.print(f"    [dim]Explanation: {explanation}[/dim]")


if __name__ == "__main__":
    main()
