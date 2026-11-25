"""Content-addressed cache of validated responses. API failures propagate."""

import json
import logging
import time
from threading import BoundedSemaphore
from filelock import FileLock
import numpy as np
from jsonschema import validate as validate_schema, ValidationError
from .common import digest, save


class ConcurrentClient:
    """Share the annotation request limit across cluster and candidate threads."""

    def __init__(self, api, limit):
        self.api = api
        self.body = api.body
        self.model = api.model
        self.slots = BoundedSemaphore(limit)

    def ask(self, stage, body, check):
        with self.slots:
            return self.api.ask(stage, body, check)

    def embedding(self, name):
        with self.slots:
            return self.api.embedding(name)


class Client:
    def __init__(self, model, directory):
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(timeout=240, max_retries=3)
        self.directory = directory

    def body(self, messages, schema=None):
        body = dict(model=self.model, reasoning={"effort": "low"}, input=messages)
        if schema:
            body["text"] = schema
        return body

    def ask(self, stage, body, check):
        path = self.directory / stage / (digest(body) + ".json")

        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock"):
            return self._validated_response(stage, body, check, path)

    def _validated_response(self, stage, body, check, path):
        def validated(result):
            if "text" in body:
                validate_schema(result, body["text"]["format"]["schema"])
            check(result)
            return result

        if path.exists():
            return validated(json.loads(path.read_text())["result"])
        wire = body
        if stage == "judgement" and self.model == "gpt-6.1-sol":
            messages = [dict(message) for message in body["input"]]
            for message in messages[:2]:
                message["content"] = [
                    dict(
                        type="input_text",
                        text=message["content"],
                        prompt_cache_breakpoint={"mode": "explicit"},
                    )
                ]
            wire = dict(
                body,
                input=messages,
                extra_body={"prompt_cache_options": {"mode": "explicit", "ttl": "30m"}},
            )
        elif stage == "mapping" and self.model == "gpt-6.1-sol":
            wire = dict(
                body,
                extra_body={"prompt_cache_options": {"mode": "explicit", "ttl": "30m"}},
            )
        for attempt in range(5):
            response = self.client.responses.create(**wire)
            try:
                if response.status != "completed":
                    raise ValueError(f"Response status {response.status}")
                raw = response.output_text.strip()
                if raw.startswith("```"):
                    raw = raw.split("\n", 1)[1].rsplit("```", 1)[0]
                result = validated(json.loads(raw))
            except (
                ValueError,
                KeyError,
                IndexError,
                TypeError,
                AttributeError,
                AssertionError,
                ValidationError,
            ) as exc:
                logging.warning(
                    "Invalid response stage=%s attempt=%d: %s", stage, attempt + 1, exc
                )
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
                continue
            save(
                path,
                dict(
                    request=body,
                    result=result,
                    response_id=response.id,
                    model=response.model,
                    **(wire.get("extra_body") or {}),
                    usage=response.usage.model_dump() if response.usage else None,
                ),
            )
            return result

    def embedding(self, name):
        model = "text-embedding-3-large"
        path = self.directory / "embeddings" / (digest([model, name]) + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock"):
            if not path.exists():
                vec = (
                    self.client.embeddings.create(model=model, input=name)
                    .data[0]
                    .embedding
                )
                save(path, vec)
        return np.asarray(json.loads(path.read_text()), dtype=np.float32)
