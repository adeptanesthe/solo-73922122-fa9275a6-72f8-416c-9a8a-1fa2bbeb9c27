"""In-memory dataset sessions.

An upload is parsed once and cached under an opaque session id. Replays
with different moving-average windows reuse the same parsed dataset.
"""

from __future__ import annotations

import secrets
import threading
from collections import OrderedDict
from dataclasses import dataclass

from .core import Dataset

MAX_SESSIONS = 32


@dataclass
class Session:
    id: str
    name: str
    dataset: Dataset


class SessionStore:
    def __init__(self, max_sessions: int = MAX_SESSIONS) -> None:
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._lock = threading.Lock()
        self._max = max_sessions

    def create(self, dataset: Dataset, name: str) -> Session:
        with self._lock:
            sid = secrets.token_urlsafe(12)
            session = Session(id=sid, name=name, dataset=dataset)
            self._sessions[sid] = session
            while len(self._sessions) > self._max:
                self._sessions.popitem(last=False)
            return session

    def get(self, sid: str) -> Session | None:
        with self._lock:
            session = self._sessions.get(sid)
            if session is not None:
                self._sessions.move_to_end(sid)
            return session

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()


store = SessionStore()
