"""--reasoning-by-step and --reasoning-instruction: how much a request reasons, and what it is told of it."""

import json
import re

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
    "<tool_use_error>",
)

# A shell's exit code other than 0 on the first or the last line, where clients write it.
_EXIT_CODE = re.compile(
    r"\Aexit code:? *-?0*[1-9]|^exit code:? *-?0*[1-9]\d*\s*\Z",
    re.IGNORECASE | re.MULTILINE,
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
    text opens or by the exit code it ends with. A result that only mentions an error further on did not fail."""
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
    return text[:64].lower().startswith(_FAILED_OPENINGS) or bool(
        _EXIT_CODE.search(text)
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


# What a later opening writes the tools' names in place of, by the step it is for.
NAMES = {CONTINUED: "{tool}", FAILED: "{failed}"}
_TOOL_NAME = re.compile(r"[\w.:-]{1,64}")


def _answering_tools(messages):
    """The names of the tools whose results end the messages, those that failed alone if any did; three at most."""
    ends, calls = [], {}
    for message in reversed(messages):
        if message.get("role") == "assistant":
            calls = {
                call.get("id"): call.get("function", {}).get("name")
                for call in message.get("tool_calls") or ()
            }
            break
        ends.append(message)
    failed = [end for end in ends if result_failed(end.get("content"))]
    names = (
        calls.get(end.get("tool_call_id")) or end.get("name")
        for end in reversed(failed or ends)
    )
    known = [name for name in names if name and _TOOL_NAME.fullmatch(name)]
    return ", ".join(list(dict.fromkeys(known))[:3])


def later_opening(messages, lines):
    """The opening of an answer that is not the first: of the lines for this kind of step, in turn by the number of
    the answer alone, so that a request asked again renders alike."""
    number = 1 + sum(message.get("role") == "assistant" for message in messages)
    mark = NAMES.get(step_of(messages))
    names = _answering_tools(messages) if mark else ""
    fit = [line for line in lines if names and mark in line]
    fit = fit or [line for line in lines if not any(m in line for m in NAMES.values())]
    if not fit:
        return ""
    line = fit[(number - 2) % len(fit)].replace("{step}", str(number))
    return "" if line == "none" else line.replace(mark or "{tool}", names)


def openings_pattern(lines):
    """Matches what the lines write."""
    written = sorted({line for line in lines if line and line != "none"}, key=len)
    names = rf"{_TOOL_NAME.pattern}(?:, {_TOOL_NAME.pattern}){{0,2}}"
    marks = {"{step}": r"\d+"} | dict.fromkeys(NAMES.values(), names)
    patterns = []
    for line in reversed(written):
        pattern = re.escape(line)
        for mark, stands in marks.items():
            pattern = pattern.replace(re.escape(mark), stands)
        patterns.append(pattern)
    return re.compile("|".join(patterns))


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
