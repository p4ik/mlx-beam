"""The tool-call parser of Qwen4: the markup of qwen3_coder, each value typed by
the tool's schema."""

from __future__ import annotations

from mlx_beam.tool_schema import decode_value, typed_arguments


def parse_tool_call(text: str, tools=None):
    """One call: qwen3_coder's reading of the markup, each value typed by
    `decode_value`. A parameter named twice, or one that the closed schema of a
    strict tool rules out, raises `ValueError`."""
    from mlx_beam._vendor.mlx_lm.tool_parsers import qwen3_coder as parser

    found = parser._function_regex.findall(text)
    if not found:
        raise ValueError("No function provided.")
    # Its reference takes any name in front of a line break.
    name, values = parser.parameters_of(found[0], tools, keeps_any_name=True)
    arguments = typed_arguments(name, values, tools, decode_value)
    return {"name": name, "arguments": arguments}
