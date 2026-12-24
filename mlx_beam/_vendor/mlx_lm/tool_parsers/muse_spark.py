# Copyright © 2026 Apple Inc.

"""Tool call parser for Muse Spark (XML_ATEM).

The block is the one of atem.py, which reads a value by the tool's schema.
"""

from .atem import parse_tool_call

__all__ = ["parse_tool_call", "tool_call_start", "tool_call_end"]

tool_call_start = "<atem:function_calls>"
tool_call_end = "</atem:function_calls>"
