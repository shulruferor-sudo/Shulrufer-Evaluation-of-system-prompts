from __future__ import annotations

from collections.abc import Callable
from importlib       import import_module
from os              import environ
from time            import monotonic
from typing          import Optional
from urllib.parse    import urlsplit

from requests import post

from .contracts import Message, Reply, Request, Text, checked


Chat = Callable[[str, tuple[Message, ...]], Reply]


@checked
def endpoint(base_url: Text, api_key: Optional[str] = None) -> Chat:
    url = urlsplit(base_url)

    local = url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1", "::1"}

    if not url.hostname or (url.scheme != "https" and not local) or url.username is not None or url.query or url.fragment:
        raise ValueError("Provide an HTTPS API base URL or a local HTTP endpoint without credentials, query or fragment.")

    headers = {"Authorization": "Bearer " + api_key} if api_key else {}


    @checked
    def chat(model: Text, messages: tuple[Message, ...]) -> Reply:
        payload = dict(model=model, messages=[message.model_dump() for message in messages], stream=False, temperature=0)

        response = post(base_url.rstrip("/") + "/chat/completions", headers=headers, json=payload, timeout=(10, 120), allow_redirects=False)

        response.raise_for_status()

        data = response.json()

        choice = data["choices"][0]

        if choice["finish_reason"] != "stop":
            raise ValueError("The provider did not return a complete response.")

        usage = data.get("usage") or {}

        return Reply(model=data["model"], text=choice["message"]["content"], tokens=usage.get("total_tokens"), cost=usage.get("cost"))

    return chat


@checked
def request(chat: Chat, model: Text, messages: tuple[Message, ...]) -> Request:
    start = monotonic()

    reply = chat(model, messages)

    return Request(model=model, messages=messages, reply=reply, seconds=round(monotonic() - start, 4))


@checked
def configured_chat() -> tuple[Chat, Text, Text]:
    if "EVAL_BASE_URL" in environ:
        return endpoint(environ["EVAL_BASE_URL"], environ.get("EVAL_API_KEY")), environ["EVAL_PERFORMER"], environ["EVAL_JUDGE"]

    host = environ.get("MODEL_PROXY_HOST", "").rstrip("/")

    if host != "https://mp.kaggle.net" or not environ.get("MODEL_PROXY_API_KEY"):
        raise RuntimeError("Configure EVAL_BASE_URL, EVAL_PERFORMER and EVAL_JUDGE or use a supported Colab runtime.")

    available = sorted(name for name in import_module("google.colab.ai").list_models() if name.startswith("google/gemini-") and not any(kind in name for kind in ("audio", "image", "tts", "live", "robotics", "embedding")))

    performer = next((name for name in reversed(available) if "flash" in name), None)

    judge = next((name for name in reversed(available) if name != performer), None)

    if not performer or not judge:
        raise RuntimeError("This runtime does not provide two suitable text models.")

    return endpoint(host + "/models/openapi", environ["MODEL_PROXY_API_KEY"]), performer, judge
