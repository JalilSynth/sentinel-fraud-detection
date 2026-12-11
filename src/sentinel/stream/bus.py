"""Message bus for the real-time pipeline: Redpanda (Kafka API) or an in-memory stand-in.

Both implement the same tiny interface, so the scorer, the replay producer and the tests do
not care which one is running:

* ``publish(topic, value, key=None)``
* ``consume(topic, group, max_messages=None, timeout=1.0)`` -> iterator of dicts
* ``flush()``

Redpanda is a single-binary, Kafka-compatible broker that starts in seconds with
``docker compose up redpanda``; the client is ``confluent-kafka`` (``pip install -e
".[stream]"``).
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterator


def _dumps(value: dict) -> bytes:
    return json.dumps(value, default=str, separators=(",", ":")).encode()


class InMemoryBus:
    """Single-process bus with per-group offsets; used by tests and ``sentinel stream-demo``."""

    def __init__(self):
        self._topics: dict[str, list[dict]] = defaultdict(list)
        self._offsets: dict[tuple[str, str], int] = defaultdict(int)

    def publish(self, topic: str, value: dict, key: str | None = None) -> None:
        self._topics[topic].append(json.loads(_dumps(value)))

    def flush(self) -> None:
        pass

    def consume(
        self, topic: str, group: str, max_messages: int | None = None, timeout: float = 1.0
    ) -> Iterator[dict]:
        n = 0
        log = self._topics[topic]
        while self._offsets[(topic, group)] < len(log):
            if max_messages is not None and n >= max_messages:
                return
            msg = log[self._offsets[(topic, group)]]
            self._offsets[(topic, group)] += 1
            n += 1
            yield msg

    def size(self, topic: str) -> int:
        return len(self._topics[topic])


class KafkaBus:
    """Redpanda / Kafka through ``confluent-kafka``."""

    def __init__(self, bootstrap: str = "localhost:19092", **config):
        from confluent_kafka import Producer

        self.bootstrap = bootstrap
        self._config = config
        self._producer = Producer({"bootstrap.servers": bootstrap, "linger.ms": 5, **config})

    def publish(self, topic: str, value: dict, key: str | None = None) -> None:
        while True:
            try:
                self._producer.produce(topic, _dumps(value), key=key)
                break
            except BufferError:  # local queue full: let it drain
                self._producer.poll(0.5)
        self._producer.poll(0)

    def flush(self) -> None:
        self._producer.flush(30)

    def consume(
        self,
        topic: str,
        group: str,
        max_messages: int | None = None,
        timeout: float = 1.0,
        idle_timeout: float | None = 10.0,
    ) -> Iterator[dict]:
        """Yield messages; stops after ``max_messages`` or ``idle_timeout`` seconds without
        any (``None`` = run forever)."""
        import time

        from confluent_kafka import Consumer

        consumer = Consumer(
            {
                "bootstrap.servers": self.bootstrap,
                "group.id": group,
                "auto.offset.reset": "earliest",
                "enable.auto.commit": True,
                **self._config,
            }
        )
        consumer.subscribe([topic])
        n, last = 0, time.time()
        try:
            while max_messages is None or n < max_messages:
                msg = consumer.poll(timeout)
                if msg is None:
                    if idle_timeout is not None and time.time() - last > idle_timeout:
                        return
                    continue
                if msg.error():
                    continue
                last = time.time()
                n += 1
                yield json.loads(msg.value())
        finally:
            consumer.close()
