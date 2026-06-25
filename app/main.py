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

import base64
import json
import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from app.agent import root_agent

# 1. Logging: Standard Python logging for console logs
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("expense_agent_server")

# 2. Telemetry: Ensure otel_to_cloud=False (telemetry exporters to Cloud Trace/Logging are not enabled)
# Since we are using standard python logging and not calling ADK cloud telemetry initialization,
# otel_to_cloud defaults to False.

app = FastAPI(title="Ambient Expense Approval Agent Local Web Service")

# Setup ADK Runner with InMemory Session Service
session_service = InMemorySessionService()
runner = Runner(
    agent=root_agent,
    session_service=session_service,
    app_name="ambient-expense-agent",
    auto_create_session=True
)


class PubSubMessage(BaseModel):
    data: str | dict | None = None
    messageId: str = "default_id"
    publishTime: str | None = None


class PubSubPayload(BaseModel):
    message: PubSubMessage
    subscription: str = ""


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/")
@app.post("/apps/expense_agent/trigger/pubsub")
async def handle_pubsub_message(payload: PubSubPayload) -> dict:
    """Handles incoming Pub/Sub push messages.

    Normalizes subscription path to keep session ID clean.
    """
    # 1. Normalize subscription path to a short name
    sub_path = payload.subscription
    if sub_path and "/" in sub_path:
        short_subscription_name = sub_path.split("/")[-1]
    else:
        short_subscription_name = sub_path or "default_subscription"

    logger.info(
        "Received Pub/Sub message. Subscription normalized to: %s",
        short_subscription_name,
    )

    # 2. Extract and decode data payload
    msg = payload.message
    data_val = msg.data

    decoded_data = None
    if isinstance(data_val, str):
        try:
            # Check if it is base64 encoded by trying to decode it
            decoded_bytes = base64.b64decode(data_val.encode("utf-8"), validate=True)
            decoded_str = decoded_bytes.decode("utf-8")
            decoded_data = json.loads(decoded_str)
        except Exception:
            # Fallback to direct JSON parsing if not valid base64
            try:
                decoded_data = json.loads(data_val)
            except Exception as e:
                logger.error("Failed to parse text message data as JSON: %s", e)
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid JSON string in message data: {e}",
                ) from e
    elif isinstance(data_val, dict):
        decoded_data = data_val
    else:
        logger.error("Message data is empty or in invalid format")
        raise HTTPException(
            status_code=400, detail="Empty or invalid message data format"
        )

    logger.info("Decoded message payload: %s", decoded_data)

    # 3. Create unique, readable session ID incorporating the short name
    session_id = f"{short_subscription_name}-{msg.messageId}"
    logger.info("Starting workflow for session: %s", session_id)

    # 4. Feed the message into the workflow runner
    new_message = types.Content(
        role="user",
        parts=[types.Part.from_text(text=json.dumps({"data": decoded_data}))],
    )

    try:
        events = list(
            runner.run(
                new_message=new_message,
                user_id=short_subscription_name,
                session_id=session_id,
            )
        )
    except Exception as e:
        logger.error("Workflow execution failed: %s", e, exc_info=True)
        raise HTTPException(
            status_code=500, detail=f"Workflow execution failed: {e}"
        ) from e

    # 5. Extract output and determine if paused on interrupt
    final_output = None
    interrupt_signal = None

    for event in events:
        if event.output:
            final_output = event.output
        if event.long_running_tool_ids:
            interrupt_signal = event.long_running_tool_ids

    if interrupt_signal:
        logger.info(
            "Workflow paused for human approval on session %s", session_id
        )
        return {
            "status": "paused",
            "session_id": session_id,
            "message": "Workflow paused. Manual human approval is required.",
            "details": {"interrupt_ids": interrupt_signal},
        }

    logger.info(
        "Workflow finished successfully for session %s. Output: %s",
        session_id,
        final_output,
    )
    return {
        "status": "completed",
        "session_id": session_id,
        "output": final_output,
    }


class ResumePayload(BaseModel):
    decision: str


@app.post("/resume/{session_id}")
async def resume_workflow(session_id: str, payload: ResumePayload) -> dict:
    """Endpoint to manually resume an interrupted workflow session."""
    logger.info(
        "Resuming workflow session: %s with decision: %s",
        session_id,
        payload.decision,
    )

    # Resolve the correct user_id from the session history, or fallback to the subscription name prefix
    user_id = "default_subscription"
    app_sessions = getattr(session_service, "sessions", {}).get("ambient-expense-agent", {})
    for uid, sessions in app_sessions.items():
        if session_id in sessions:
            user_id = uid
            break
    else:
        if "-" in session_id:
            user_id = session_id.rsplit("-", 1)[0]

    resume_message = types.Content(
        role="user",
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    id="human_decision",
                    name="human_decision",
                    response={"decision": payload.decision},
                )
            )
        ],
    )

    try:
        events = list(
            runner.run(
                new_message=resume_message, user_id=user_id, session_id=session_id
            )
        )
    except Exception as e:
        logger.error("Workflow resumption failed: %s", e, exc_info=True)
        raise HTTPException(
            status_code=500, detail=f"Workflow resumption failed: {e}"
        ) from e

    final_output = None
    for event in events:
        if event.output:
            final_output = event.output

    logger.info(
        "Workflow finished successfully after resume for session %s. Output: %s",
        session_id,
        final_output,
    )
    return {
        "status": "completed",
        "session_id": session_id,
        "output": final_output,
    }
