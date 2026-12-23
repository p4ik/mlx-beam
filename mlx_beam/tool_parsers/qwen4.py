"""The tool-call parser of Qwen4: the markup of qwen3_coder, each value typed by
the tool's schema."""

from __future__ import annotations

from mlx_beam.tool_schema import decode_value, schema_for


def parse_tool_call(text: str, tools=None):
    """One call: qwen3_coder's reading of the markup, its CRLF line ends
    read as LF first, and each value typed by `decode_value`. A parameter
    named twice, or one a closed schema rules out, raises `ValueError`."""
    from mlx_beam._vendor.mlx_lm.tool_parsers import qwen3_coder as parser

    found = parser._function_regex.findall(_markup_lf(text))
    if not found:
        raise ValueError("No function provided.")
    head = parser._name_regex.match(found[0])
    if head is None:
        raise ValueError("No function name provided.")
    name = head.group(1)
    # Read as the ladder that checks the call reads it, a flat tool's too.
    schema = repair.schema_for(tools, name) or {}
    schemas = schema.get("properties")
    schemas = schemas if isinstance(schemas, dict) else {}
    closed = set(schemas) if schema.get("additionalProperties") is False else None
    arguments = {}
    for chunk in parser._parameter_bodies(found[0][head.end() :]):
        match = parser._name_regex.match(chunk)
        if match is None:
            continue
        key = match.group(1)
        if key in arguments:
            raise ValueError(f"Parameter {key!r} given twice.")
        if closed is not None and key not in closed:
            raise ValueError(f"Parameter {key!r} is not in the schema.")
        value = chunk[match.end() :]
        value = value[1:] if value.startswith("\n") else value
        value = value[:-1] if value.endswith("\n") else value
        arguments[key] = decode_value(value, schemas.get(key))
    return {"name": name, "arguments": arguments}


def _markup_lf(text: str) -> str:
    """`text` with each `\\r\\n` of the call's markup as `\\n`: at the call's
    end, after a parameter's name and before its end tag. The places are
    found as qwen3_coder finds them, so a value keeps every character, a
    literal end tag and its line ends included."""
    from mlx_beam._vendor.mlx_lm.tool_parsers import qwen3_coder as parser

    if text.endswith("</function>\r\n"):
        text = text[:-2] + "\n"
    call = parser._function_regex.search(text)
    if call is None:
        return text
    body = call.group(1)
    starts = [m.end() for m in parser._parameter_start.finditer(body)]
    out = [body[: starts[0]] if starts else body]
    for i, start in enumerate(starts):
        stop = starts[i + 1] - len("<parameter=") if i + 1 < len(starts) else None
        chunk = body[start:stop]
        # The parameter ends at the last end tag before the next one starts.
        close = chunk.rfind(parser._parameter_end)
        name = parser._name_regex.match(chunk)
        if close >= 0 and name is not None and name.end() <= close:
            value = chunk[name.end() : close]
            if value.startswith("\r\n"):
                value = value[1:]
            if value.endswith("\r\n"):
                value = value[:-2] + "\n"
            chunk = chunk[: name.end()] + value + chunk[close:]
        if i:
            out.append("<parameter=")
        out.append(chunk)
    return text[: call.start(1)] + "".join(out) + text[call.end(1) :]
