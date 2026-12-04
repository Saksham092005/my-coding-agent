import json
from dataclasses import asdict, replace

from myagent.core.types import Message, Prompt, Reply, ToolResult, ToolSpec

DEFAULT_CONTEXT_BYTES = 12_000
TRUNCATED = "\n[Tool output truncated to fit the context budget.]"


class ContextLimit(RuntimeError):
    """The fixed prompt or latest tool batch is too large for the context budget."""


def _size(messages: tuple[Message | ToolSpec, ...]) -> int:
    return sum(1 + len(json.dumps(asdict(message), separators=(",", ":"))) for message in messages)


def _fit_latest(batch: tuple[Message, ...], budget: int) -> tuple[Message, ...]:
    if _size(batch) <= budget:
        return batch
    reply, *results = batch
    assert isinstance(reply, Reply)
    reply = replace(reply, thinking="")
    batch = (reply, *results)
    if _size(batch) <= budget:
        return batch

    minimum = tuple(replace(result, content=TRUNCATED) if isinstance(result, ToolResult)
                    and len(json.dumps(result.content)) > len(json.dumps(TRUNCATED)) else result
                    for result in results)
    remaining = budget - _size((reply, *minimum))
    if remaining < 0:
        raise ContextLimit("The latest tool call and its result metadata exceed the context budget.")
    clipped = []
    long_results = sum(original is not fallback for original, fallback in zip(results, minimum))
    for original, fallback in zip(results, minimum):
        if fallback is original:
            clipped.append(original)
            continue
        share = remaining // long_results
        ceiling = _size((fallback,)) + share
        if _size((original,)) <= ceiling:
            chosen = original
        else:
            lower, upper = 0, len(original.content)
            while lower < upper:
                middle = (lower + upper + 1) // 2
                trial = replace(original, content=original.content[:middle] + TRUNCATED)
                if _size((trial,)) <= ceiling:
                    lower = middle
                else:
                    upper = middle - 1
            chosen = replace(original, content=original.content[:lower] + TRUNCATED)
        clipped.append(chosen)
        remaining -= _size((chosen,)) - _size((fallback,))
        long_results -= 1
    return (reply, *clipped)


def fit_context(
    system: tuple[Prompt, ...], user: Prompt, previous: tuple[tuple[Message, ...], ...],
    batches: list[tuple[Message, ...]], tools: tuple[ToolSpec, ...], budget: int,
) -> tuple[Message, ...]:
    remaining = budget - _size((*system, user, *tools))
    if remaining < 0:
        raise ContextLimit("The current prompt, project instructions, and tool definitions exceed the context budget.")

    active = []
    if batches:
        latest = _fit_latest(batches[-1], remaining)
        active.append(latest)
        remaining -= _size(latest)
        for batch in reversed(batches[:-1]):
            cost = _size(batch)
            if cost > remaining:
                break
            active.append(batch)
            remaining -= cost

    prior = []
    for turn in reversed(previous):
        cost = _size(turn)
        if cost > remaining:
            turn = (turn[0], turn[-1])
            cost = _size(turn)
        if cost > remaining:
            break
        prior.append(turn)
        remaining -= cost

    return (*system, *(message for turn in reversed(prior) for message in turn), user,
            *(message for batch in reversed(active) for message in batch))
