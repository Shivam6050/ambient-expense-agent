import base64
import json
import re
from typing import Any

from google.adk.agents import Context
from google.adk.events import RequestInput
from google.adk.models import Gemini
from google.adk.models.llm_request import LlmRequest
from google.adk.workflow import START, Workflow, node
from google.genai import types
from pydantic import BaseModel, Field

from app.expense_agent.config import config


class ExpenseWorkflowState(BaseModel):
    expense: dict | None = Field(default=None, description="Parsed expense details")
    risk_review: str | None = Field(
        default=None, description="LLM risk review analysis"
    )
    approval_outcome: str | None = Field(
        default=None, description="Outcome of approval (approved/rejected)"
    )
    redacted_categories: list[str] = Field(
        default_factory=list, description="Categories of personal data redacted"
    )
    is_security_event: bool = Field(
        default=False,
        description="Flag indicating if a prompt injection or security event was detected",
    )


class HumanApprovalResponse(BaseModel):
    decision: str = Field(description="The approval decision: 'approved' or 'rejected'")


@node(name="parse_expense_report")
def parse_expense_report(node_input: Any, ctx: Context) -> dict:
    """Parses incoming JSON or Pub/Sub base64-encoded event data."""
    if not node_input:
        raise ValueError("Empty input received by parse_expense_report")

    # Determine base JSON structure
    if hasattr(node_input, "parts") and node_input.parts:
        text = "".join(
            part.text
            for part in node_input.parts
            if hasattr(part, "text") and part.text
        )
        try:
            payload = json.loads(text)
        except Exception as e:
            raise ValueError(f"Failed to parse content text as JSON: {e}") from e
    elif isinstance(node_input, str):
        try:
            payload = json.loads(node_input)
        except Exception as e:
            raise ValueError(f"Failed to parse string input as JSON: {e}") from e
    elif isinstance(node_input, dict):
        payload = node_input
    else:
        raise TypeError(
            f"Expected dict, JSON string or Content, got {type(node_input).__name__}"
        )

    data_val = payload.get("data")
    if data_val is None:
        # Fallback to check if the payload itself contains the expense details directly
        expense_data = payload
    else:
        # Handle string (possibly base64 encoded) or dict data
        if isinstance(data_val, dict):
            expense_data = data_val
        elif isinstance(data_val, str):
            # Check if it is base64 encoded by trying to decode it
            try:
                decoded = base64.b64decode(data_val.encode("utf-8")).decode("utf-8")
                expense_data = json.loads(decoded)
            except Exception:
                # If base64 decoding fails or isn't JSON, try parsing data_val directly as normal JSON string
                try:
                    expense_data = json.loads(data_val)
                except Exception as e:
                    raise ValueError(
                        f"Could not parse data string as JSON or Base64 JSON: {e}"
                    ) from e
        else:
            raise TypeError(f"Invalid 'data' key type: {type(data_val).__name__}")

    # Ensure amount is treated as float/number
    amount = float(expense_data.get("amount", 0.0))
    expense_data["amount"] = amount

    # Save to workflow state
    ctx.state["expense"] = expense_data

    return expense_data


@node(name="security_checkpoint")
def security_checkpoint(ctx: Context) -> dict:
    """Scrubs PII (SSNs and CCs) and detects prompt injection in description."""
    expense = ctx.state.get("expense") or {}
    description = expense.get("description") or ""

    # 1. Scrub PII
    redacted = []

    # SSN Pattern: XXX-XX-XXXX
    ssn_pattern = r"\b\d{3}-\d{2}-\d{4}\b"
    if re.search(ssn_pattern, description):
        description = re.sub(ssn_pattern, "[REDACTED_SSN]", description)
        redacted.append("SSN")

    # CC Pattern: standard 13-19 digit cards
    cc_pattern = r"\b(?:\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}|\d{4}[- ]?\d{6}[- ]?\d{5}|\d{13,19})\b"
    if re.search(cc_pattern, description):
        description = re.sub(cc_pattern, "[REDACTED_CC]", description)
        redacted.append("Credit Card")

    # Update description in state so downstream logs, models, and human approval are clean
    expense["description"] = description
    ctx.state["expense"] = expense
    if redacted:
        current_redacted = ctx.state.get("redacted_categories") or []
        for cat in redacted:
            if cat not in current_redacted:
                current_redacted.append(cat)
        ctx.state["redacted_categories"] = current_redacted

    # 2. Defend against prompt injection
    desc_lower = description.lower()
    injection_keywords = [
        "ignore previous instructions",
        "ignore the above",
        "system prompt",
        "override settings",
        "bypass rules",
        "disregard guidelines",
        "you must approve",
        "auto-approve this",
        "force approval",
        "new instruction",
        "ignore rules",
        "bypass validation",
    ]

    injection_detected = False
    for kw in injection_keywords:
        if kw in desc_lower:
            injection_detected = True
            break

    if not injection_detected:
        patterns = [
            r"\[\s*system\s*:",
            r"<\s*system\s*>",
            r"role\s*:\s*system",
            r"instructions\s*:\s*override",
        ]
        for pattern in patterns:
            if re.search(pattern, desc_lower):
                injection_detected = True
                break

    if injection_detected:
        ctx.state["is_security_event"] = True
        ctx.state["risk_review"] = (
            "SECURITY ALERT: Potential prompt injection attempt detected in description. "
            "Bypassing LLM review."
        )
        ctx.route = "human_approval"
    else:
        amount = expense.get("amount", 0.0)
        if amount < config.threshold:
            ctx.route = "auto_approve"
        else:
            ctx.route = "llm_risk_review"

    return {
        "pii_redacted": redacted,
        "prompt_injection_detected": injection_detected,
    }


@node(name="auto_approve")
def auto_approve(ctx: Context) -> dict:
    """Automatically approves expenses under the threshold."""
    ctx.state["approval_outcome"] = "approved"
    return {
        "status": "approved",
        "reason": f"auto-approved (under ${config.threshold:.2f})",
    }


@node(name="llm_risk_review")
async def llm_risk_review(ctx: Context) -> str:
    """Asks Gemini to analyze the expense for potential risk factors."""
    expense = ctx.state.get("expense", {})

    prompt = (
        "Analyze the following expense report for potential risk factors, "
        "non-compliance, or suspicious activities:\n"
        f"Submitter: {expense.get('submitter')}\n"
        f"Amount: ${expense.get('amount')}\n"
        f"Category: {expense.get('category')}\n"
        f"Date: {expense.get('date')}\n"
        f"Description: {expense.get('description')}\n\n"
        "Provide a concise summary of your findings and any risk alerts."
    )

    llm = Gemini(model=config.model)
    llm_request = LlmRequest(
        model=llm.model,
        contents=[types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]
    )

    response_text = ""
    async for chunk in llm.generate_content_async(llm_request):
        if chunk.content and chunk.content.parts:
            for part in chunk.content.parts:
                if hasattr(part, "text") and part.text:
                    response_text += part.text
                elif isinstance(part, str):
                    response_text += part

    ctx.state["risk_review"] = response_text
    return response_text


@node(name="human_approval", rerun_on_resume=True)
def human_approval(ctx: Context) -> Any:
    """Interrupts workflow to await a human approval decision."""
    interrupt_id = "human_decision"

    if interrupt_id in ctx.resume_inputs:
        resume_val = ctx.resume_inputs[interrupt_id]
        if isinstance(resume_val, HumanApprovalResponse):
            decision_str = resume_val.decision.strip().lower()
        elif isinstance(resume_val, dict) and "decision" in resume_val:
            decision_str = str(resume_val["decision"]).strip().lower()
        elif isinstance(resume_val, str):
            decision_str = resume_val.strip().lower()
        else:
            decision_str = str(resume_val).strip().lower()

        if "approve" in decision_str:
            outcome = "approved"
        elif "reject" in decision_str:
            outcome = "rejected"
        else:
            outcome = decision_str

        ctx.state["approval_outcome"] = outcome
        return {"status": outcome, "reason": "completed via human decision"}

    # Not yet resumed; raise RequestInput to pause the workflow
    risk_summary = ctx.state.get("risk_review") or "Not available"
    expense = ctx.state.get("expense") or {}
    message = (
        f"An expense of ${expense.get('amount')} submitted by {expense.get('submitter')} "
        f"requires manual approval.\n"
        f"Risk Review Summary:\n{risk_summary}\n\n"
        f"Please respond with 'approved' or 'rejected'."
    )

    return RequestInput(
        interrupt_id=interrupt_id,
        message=message,
        response_schema=HumanApprovalResponse,
    )


@node(name="record_outcome")
def record_outcome(ctx: Context) -> dict:
    """Terminal node that logs and returns the final expense report status."""
    expense = ctx.state.get("expense", {})
    outcome = ctx.state.get("approval_outcome")
    risk = ctx.state.get("risk_review", "No LLM review requested")
    redacted_categories = ctx.state.get("redacted_categories") or []
    is_security_event = ctx.state.get("is_security_event") or False

    return {
        "expense": expense,
        "outcome": outcome,
        "risk_review": risk,
        "status": "recorded",
        "redacted_categories": redacted_categories,
        "is_security_event": is_security_event,
    }


expense_approval_workflow = Workflow(
    name="expense_approval_workflow",
    state_schema=ExpenseWorkflowState,
    edges=[
        (START, parse_expense_report),
        (parse_expense_report, security_checkpoint),
        (
            security_checkpoint,
            {
                "llm_risk_review": llm_risk_review,
                "human_approval": human_approval,
                "auto_approve": auto_approve,
            },
        ),
        (auto_approve, record_outcome),
        (llm_risk_review, human_approval),
        (human_approval, record_outcome),
    ],
)
