"""Public entry point for Agent 18.

This module exposes the compiled incident investigator as ``agent`` so the
project follows the same import convention as the other agents.
"""

from agents.investigator import IncidentState, investigator

agent = investigator

__all__ = ["IncidentState", "agent", "investigator"]