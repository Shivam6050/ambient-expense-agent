# ruff: noqa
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

import datetime
from zoneinfo import ZoneInfo

from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.models import Gemini
from google.genai import types

import os
import google.auth
from google.auth.exceptions import DefaultCredentialsError
from dotenv import load_dotenv

load_dotenv()

# Select API backend based on whether GOOGLE_API_KEY (AI Studio) is provided
google_api_key = os.environ.get("GOOGLE_API_KEY")
if google_api_key:
    os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "False"
    if not os.environ.get("GOOGLE_CLOUD_PROJECT"):
        os.environ["GOOGLE_CLOUD_PROJECT"] = "placeholder-project-id"
    # Even if using GOOGLE_API_KEY, mock google.auth.default to prevent vertexai/aiplatform global initializers
    # from crashing if there are no default GCP credentials on the host.
    from google.auth import credentials

    class DummyCredentials(credentials.Credentials):
        def refresh(self, request):
            pass

    google.auth.default = lambda *args, **kwargs: (
        DummyCredentials(),
        os.environ["GOOGLE_CLOUD_PROJECT"],
    )
else:
    try:
        _, project_id = google.auth.default()
        if project_id:
            os.environ["GOOGLE_CLOUD_PROJECT"] = project_id
        else:
            if not os.environ.get("GOOGLE_CLOUD_PROJECT"):
                os.environ["GOOGLE_CLOUD_PROJECT"] = "placeholder-project-id"
        os.environ["GOOGLE_CLOUD_LOCATION"] = "global"
        os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"
    except DefaultCredentialsError:
        # Fallback to avoid import crashes when not authenticated.
        # Allows pytest and linting to run offline/pre-auth.
        if not os.environ.get("GOOGLE_CLOUD_PROJECT"):
            os.environ["GOOGLE_CLOUD_PROJECT"] = "placeholder-project-id"

        from google.auth import credentials

        class DummyCredentials(credentials.Credentials):
            def refresh(self, request):
                pass

        google.auth.default = lambda *args, **kwargs: (
            DummyCredentials(),
            os.environ["GOOGLE_CLOUD_PROJECT"],
        )

        os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"
        os.environ["GOOGLE_CLOUD_LOCATION"] = "global"


def get_weather(query: str) -> str:
    """Simulates a web search. Use it get information on weather.

    Args:
        query: A string containing the location to get weather information for.

    Returns:
        A string with the simulated weather information for the queried location.
    """
    if "sf" in query.lower() or "san francisco" in query.lower():
        return "It's 60 degrees and foggy."
    return "It's 90 degrees and sunny."


def get_current_time(query: str) -> str:
    """Simulates getting the current time for a city.

    Args:
        city: The name of the city to get the current time for.

    Returns:
        A string with the current time information.
    """
    if "sf" in query.lower() or "san francisco" in query.lower():
        tz_identifier = "America/Los_Angeles"
    else:
        return f"Sorry, I don't have timezone information for query: {query}."

    tz = ZoneInfo(tz_identifier)
    now = datetime.datetime.now(tz)
    return f"The current time for query {query} is {now.strftime('%Y-%m-%d %H:%M:%S %Z%z')}"


from app.expense_agent import expense_approval_workflow

root_agent = expense_approval_workflow

app = App(
    root_agent=root_agent,
    name="app",
)
