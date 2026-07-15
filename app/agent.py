"""Agentic intake layer; deterministic tools retain control of pattern geometry."""
import json
from .models import PatternRequest
from .pattern_engine import draft


def generate_pattern(payload: dict) -> dict:
    """Tool boundary used by an AI agent now and by richer specialist agents later."""
    request = PatternRequest.model_validate(payload)
    return draft(request).model_dump()


def agent_instructions() -> str:
    return (
        "You are a shirt-pattern intake agent. Validate that all required body "
        "measurements are present, never invent measurements, and call the "
        "generate_pattern tool only after validation. Explain any rejection briefly."
    )

