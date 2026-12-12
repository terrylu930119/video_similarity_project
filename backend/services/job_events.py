"""Job events are delivered and filtered on the ASGI loop, never in worker threads."""
from __future__ import annotations

import asyncio
import json
import time

from sse_starlette.sse import EventSourceResponse


class JobEvents:
    def __init__(self, db):
        self.db = db
        self.loop = None
        self.queues = {}

    def publish(self, event):
        loop = self.loop
        if loop and not loop.is_closed():
            event.setdefault("ts", int(time.time() * 1000))
            try:
                loop.call_soon_threadsafe(self._deliver, event)
            except RuntimeError:
                if not loop.is_closed():
                    raise

    def _deliver(self, event):
        for queue, job_id in self.queues.items():
            if job_id and job_id != event["job_id"]:
                continue
            if queue.full():
                # A slow client can recover from one authoritative snapshot.
                while not queue.empty():
                    queue.get_nowait()
                queue.put_nowait({"type": "resync", "job_id": job_id})
            queue.put_nowait(event)

    def stream(self, job_id):
        async def generate():
            queue = asyncio.Queue(maxsize=128)
            self.queues[queue] = job_id
            try:
                if job_id:
                    queue.put_nowait({"type": "resync", "job_id": job_id})
                while True:
                    event = await queue.get()
                    if job_id and event["type"] == "resync":
                        snapshot = await asyncio.to_thread(self.db.get_job, job_id)
                        if not snapshot:
                            return
                        event = {"type": "snapshot", "job_id": job_id, "job": snapshot}
                    yield {"event": "message", "data": json.dumps(event, ensure_ascii=False)}
            finally:
                self.queues.pop(queue, None)

        return EventSourceResponse(generate())
