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

import json
import logging
from unittest.mock import patch

import pytest
from google.adk.events.event import Event
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from app.agent_runtime_app import AgentEngineApp


# Helper to mock Gemini response
async def mock_generate_content_async(*args, **kwargs):
    yield LlmResponse(
        content=types.Content(
            role="model",
            parts=[
                types.Part.from_text(
                    text="Mocked LLM Risk Review analysis: No critical risk detected."
                )
            ],
        )
    )


@pytest.fixture(autouse=True)
def mock_gcp_clients():
    """Autouse fixture to mock GCP logging and other client side-effects during tests."""
    with (
        patch("google.cloud.logging.Client"),
        patch(
            "google.cloud.aiplatform.utils.resource_manager_utils.get_project_id",
            return_value="placeholder-project-id",
        ),
    ):
        yield


@pytest.fixture
def agent_app(monkeypatch: pytest.MonkeyPatch) -> AgentEngineApp:
    """Fixture to create and set up AgentEngineApp instance"""
    monkeypatch.setenv("INTEGRATION_TEST", "TRUE")

    from app.agent_runtime_app import agent_runtime

    agent_runtime.set_up()
    return agent_runtime


@pytest.mark.asyncio
@patch(
    "google.adk.models.Gemini.generate_content_async",
    side_effect=mock_generate_content_async,
)
async def test_agent_stream_query(mock_gen, agent_app: AgentEngineApp) -> None:
    """
    Integration test for the agent stream query functionality.
    Tests that the agent returns valid streaming responses for auto-approval.
    """
    expense_payload = {
        "amount": 45.50,
        "submitter": "Alice",
        "category": "Meals",
        "description": "Team lunch",
        "date": "2026-06-24",
    }
    message = json.dumps({"data": expense_payload})

    events = []
    async for event in agent_app.async_stream_query(message=message, user_id="test"):
        events.append(event)
    assert len(events) > 0, "Expected at least one chunk in response"

    has_approval_output = False
    for event in events:
        validated_event = Event.model_validate(event)
        if validated_event.output and "outcome" in validated_event.output:
            assert validated_event.output["outcome"] == "approved"
            has_approval_output = True

    assert has_approval_output, "Expected final outcome to be output"


def test_agent_feedback(agent_app: AgentEngineApp) -> None:
    """
    Integration test for the agent feedback functionality.
    Tests that feedback can be registered successfully.
    """
    feedback_data = {
        "score": 5,
        "text": "Great response!",
        "user_id": "test-user-456",
        "session_id": "test-session-456",
    }

    agent_app.register_feedback(feedback_data)

    with pytest.raises(ValueError):
        invalid_feedback = {
            "score": "invalid",
            "text": "Bad feedback",
            "user_id": "test-user-789",
            "session_id": "test-session-789",
        }
        agent_app.register_feedback(invalid_feedback)

    logging.info("All assertions passed for agent feedback test")
