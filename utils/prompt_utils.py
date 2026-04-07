from __future__ import annotations


def build_messages(prompt: str, system_prompt: str | None = None) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    return messages


def fallback_prompt(prompt: str, system_prompt: str | None = None) -> str:
    if system_prompt:
        return f"System: {system_prompt}\nUser: {prompt}\nAssistant:"
    return f"User: {prompt}\nAssistant:"