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

"""Custom trace generator script for expense agent evaluation.

Runs Basic Dataset scenarios through the local ADK runner, automates human approval
decisions, and outputs standard populated traces for grading.
"""

import os
import json
import base64
from pathlib import Path
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from app.agent import root_agent


def main():
    dataset_path = Path("tests/eval/datasets/basic-dataset.json")
    output_path = Path("artifacts/traces/generated_traces.json")

    print(f"Loading dataset from {dataset_path}...")
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    eval_cases = dataset.get("eval_cases", [])
    populated_cases = []

    print(f"Running inference on {len(eval_cases)} eval case(s)...")

    for idx, case in enumerate(eval_cases):
        case_id = case.get("eval_case_id", f"case_{idx}")
        prompt_content = case.get("prompt")
        prompt_text = prompt_content["parts"][0]["text"]

        print(f"[{case_id}] Running scenario...")

        # Setup runner and session service
        session_service = InMemorySessionService()
        runner = Runner(
            agent=root_agent,
            session_service=session_service,
            app_name="eval-agent",
            auto_create_session=True,
        )

        session_id = f"eval-session-{case_id}"
        user_id = "eval-user"

        # Create the initial user message
        new_message = types.Content(
            role="user",
            parts=[types.Part.from_text(text=prompt_text)],
        )

        # 1. Run the initial workflow steps
        events = list(
            runner.run(
                new_message=new_message,
                user_id=user_id,
                session_id=session_id,
            )
        )

        # Check if workflow paused on human approval
        interrupt_signal = None
        for event in events:
            if event.long_running_tool_ids:
                interrupt_signal = event.long_running_tool_ids
                break

        final_output = None
        resumed_events = []

        if interrupt_signal:
            print(f"[{case_id}] Workflow paused for human approval. Automating decision...")

            # Get session state to read if security event was flagged
            session = session_service.get_session_sync(
                app_name="eval-agent",
                user_id=user_id,
                session_id=session_id,
            )
            is_security_event = session.state.get("is_security_event", False)
            redacted_categories = session.state.get("redacted_categories", [])

            # Rule: approve clean requests, reject security events/prompt injections or PII leaks
            decision = "rejected" if (is_security_event or redacted_categories) else "approved"
            print(f"[{case_id}] Automated human decision: {decision} (security event = {is_security_event}, redacted = {redacted_categories})")

            # Construct the resume message
            resume_message = types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            id="human_decision",
                            name="human_decision",
                            response={"decision": decision},
                        )
                    )
                ],
            )

            # Resume workflow run
            resumed_events = list(
                runner.run(
                    new_message=resume_message,
                    user_id=user_id,
                    session_id=session_id,
                )
            )

        all_runner_events = events + resumed_events

        # Find final output from recorded node
        for event in all_runner_events:
            if event.output:
                final_output = event.output

        # Format events into standard trace JSON structure
        trace_events = []

        # 1. Input message event
        trace_events.append({
            "author": "user",
            "content": {
                "role": "user",
                "parts": [{"text": prompt_text}],
            },
        })

        # 2. Node execution events
        for event in all_runner_events:
            if event.node_info:
                path = event.node_info.path
                node_name = path.split("/")[-1].split("@")[0]
                
                # Format a friendly trace description for LLM judge
                text_desc = f"Node [{node_name}] executed."
                if event.output:
                    text_desc += f" Node Output: {json.dumps(event.output)}"
                
                trace_events.append({
                    "author": "expense_approval_workflow",
                    "content": {
                        "role": "model",
                        "parts": [{"text": text_desc}],
                    },
                })

            if event.long_running_tool_ids:
                trace_events.append({
                    "author": "expense_approval_workflow",
                    "content": {
                        "role": "model",
                        "parts": [
                            {"text": f"Workflow paused. Interrupted for tool: {event.long_running_tool_ids}"}
                        ],
                    },
                })

        # Final outcome summary
        final_summary_text = (
            f"Recorded outcome details:\n{json.dumps(final_output, indent=2)}"
        )
        trace_events.append({
            "author": "expense_approval_workflow",
            "content": {
                "role": "model",
                "parts": [{"text": final_summary_text}],
            },
        })

        # Create populated EvalCase dict
        populated_case = {
            "eval_case_id": case_id,
            "prompt": {
                "role": "user",
                "parts": [{"text": prompt_text}],
            },
            "responses": [
                {
                    "response": {
                        "role": "model",
                        "parts": [{"text": final_summary_text}],
                    }
                }
            ],
            "agent_data": {
                "turns": [
                    {
                        "turn_index": 0,
                        "turn_id": "turn_0",
                        "events": trace_events,
                    }
                ]
            },
        }
        populated_cases.append(populated_case)

    # Save to artifacts/traces/generated_traces.json
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"eval_cases": populated_cases}, f, indent=2)

    print(f"Traces successfully saved to: {output_path}")


if __name__ == "__main__":
    main()
