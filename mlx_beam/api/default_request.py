"""Whether the server's own values serve anyone: the smallest requests that
name no limit of their own go through every check a client's request passes.
Values that refuse all of them refuse every chat that leaves them to the server;
a model without a chat template is asked for a completion."""

from __future__ import annotations

from mlx_beam.api import chat, completions
from mlx_beam.api.defaults import RequestDefaults
from mlx_beam.engine import Engine, EngineDead

USER = {"role": "user", "content": "hi"}
CHAT = {"messages": [USER]}
# A template can write a long system prompt of its own where the client sends none.
WITH_SYSTEM = {"messages": [{"role": "system", "content": "hi"}, USER]}
# A client may switch thinking on or off, whatever the default says, and a template
# can write much more for one of them. The reason given is the last one's: the
# plainest chat.
SWITCHED = ({"enable_thinking": False}, {"enable_thinking": True}, {})
CHATS = tuple({**body, **said} for body in (WITH_SYSTEM, CHAT) for said in SWITCHED)
RAW = {"prompt": "hi"}

# The defaults a request can be refused for; the values stand in the message.
_NAMED = (
    "max_completion_tokens",
    "max_reasoning_tokens",
    "min_response_tokens",
    "top_k",
    "chat_template_args",
)


def _refusal(
    tokenizer, body: dict, defaults: RequestDefaults, engine: Engine | None
) -> str | None:
    """Why the server would refuse the request, or None."""
    try:
        if body is RAW:
            raw = completions.parse_completion_request(body, "", defaults)
            request = completions.to_generation_request(tokenizer, raw, defaults)
        else:
            max_context = None if engine is None else engine.max_context
            req = chat.parse_chat_request(body, "", defaults)
            request = chat.to_generation_request(tokenizer, req, defaults, max_context)
        if engine is not None:
            engine.submit(request)
    except EngineDead:
        pass  # It was never started; every check of a request comes before that.
    except (
        Exception
    ) as e:  # noqa: BLE001 - whatever it raises, no client gets an answer
        return str(e) or repr(e)
    return None


def _values(defaults: RequestDefaults, engine: Engine | None) -> str:
    named = [
        f"{name}={getattr(defaults, name)} ({defaults.sources[name]})"
        for name in _NAMED
        if getattr(defaults, name)
    ]
    if engine is not None:
        for name in ("max_context", "max_prompt_tokens"):
            if getattr(engine, name) is not None:
                named.append(f"{name}={getattr(engine, name)}")
    return ", ".join(named)


def check_default_thinking(tokenizer, defaults: RequestDefaults) -> None:
    """ValueError for a default about thinking that this model cannot follow, where
    the compatibility mode puts nothing in its place."""
    problem = chat.unmet_default(tokenizer, defaults)
    if problem is not None:
        raise ValueError(problem)


def check_default_request(
    tokenizer,
    defaults: RequestDefaults,
    engine: Engine | None = None,
    unlimited: Engine | None = None,
) -> None:
    """ValueError when `defaults` and the limits of `engine` refuse each of the
    smallest requests. Not where mlx-beam's own
    defaults on the `unlimited` engine refuse it too: then the checkpoint is
    the reason, and other requests may still be served. Neither engine needs
    to run; None leaves out what an engine checks."""
    chats = getattr(tokenizer, "has_chat_template", True)
    bodies = CHATS if chats else (RAW,)
    reason = None
    for body in bodies:
        reason = _refusal(tokenizer, body, defaults, engine)
        if reason is None:
            return
    own = RequestDefaults()
    if all(_refusal(tokenizer, body, own, unlimited) for body in bodies):
        return
    raise ValueError(
        f"every {'chat' if chats else 'completion'} request that names no limit of "
        f"its own would be refused: {reason}; the server's values are "
        f"{_values(defaults, engine)}"
    )
