"""Dual-speed inference on one resident dense Qwen backbone."""
from .qwen35_engine import Qwen35VllmUnifiedEngine as VllmUnifiedPolicy

__all__ = ["VllmUnifiedPolicy"]
