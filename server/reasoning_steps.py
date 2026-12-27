"""--reasoning-by-step and --reasoning-instruction: how much a request reasons, and what it is told of it."""

import json

# What each request was, as /status counts them.
ASKED, FAILED, CONTINUED = "asked", "failed", "continued"

# How a failed result opens where the tool answers in text; Messages' is_error
# becomes the third (dialects/anthropic.py).
_FAILED_OPENINGS = (
    "error",
    "traceback (most recent call last)",
    "tool execution failed",
    "failed",
    "fatal:",
    "exception",
    "exit code",
    "<tool_use_error>",
)


def _text(content):
    if isinstance(content, str):
        return content
    parts = content if isinstance(content, list) else []
    return "\n".join(
        part["text"]
        for part in parts
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    )


def result_failed(content):
    """Whether a tool's result says that the call failed: by its fields where it is a JSON object, else by how its
    text opens. A result that only mentions an error further on did not fail."""
    text = _text(content).lstrip()
    if text.startswith("{"):
        try:
            result = json.loads(text)
        except (ValueError, RecursionError):
            result = None
        if isinstance(result, dict):
            code = result.get("exit_code", result.get("exitCode"))
            return (
                bool(result.get("error"))
                or bool(result.get("is_error") or result.get("isError"))
                or result.get("success") is False
                or result.get("status") in ("error", "failed")
                or (isinstance(code, int) and code != 0)
            )
    opening = text[:64].lower()
    return opening.startswith(_FAILED_OPENINGS) and not opening.startswith(
        "exit code 0"
    )


def step_of(messages):
    """What the model answers: a person (or anything but tool results), a failed tool call, or results that only
    continue its work."""
    results = []
    for message in reversed(messages):
        if message.get("role") == "assistant":
            break
        if message.get("role") != "tool":
            return ASKED
        results.append(message)
    if not results:
        return ASKED
    if any(result_failed(message.get("content")) for message in results):
        return FAILED
    return CONTINUED


def instructed(messages, text):
    """The messages with the text at the end of the first, a system message, put there if there is none."""
    first = messages[0] if messages else None
    if first is None or first["role"] != "system":
        return [{"role": "system", "content": text}, *messages]
    content = first["content"]
    if isinstance(content, list):
        content = [*content, {"type": "text", "text": "\n\n" + text}]
    else:
        content = f"{content}\n\n{text}" if content else text
    return [{**first, "content": content}, *messages[1:]]
