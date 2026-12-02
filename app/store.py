"""In-memory dataset sessions and their opening-auction trials.

An upload is parsed once and cached under an opaque session id. Replays
with different moving-average windows reuse the same parsed dataset.
Trials (试算) are also kept in memory and belong to one dataset session.
"""

from __future__ import annotations

import secrets
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

from .core import Dataset
from .trading import Trial

MAX_SESSIONS = 32
MAX_TRIALS_PER_SESSION = 32


@dataclass
class Session:
    id: str
    name: str
    dataset: Dataset
    trials: "OrderedDict[str, Trial]" = field(default_factory=OrderedDict)

    def add_trial(self, trial: Trial) -> Trial:
        self.trials[trial.id] = trial
        while len(self.trials) > MAX_TRIALS_PER_SESSION:
            self.trials.popitem(last=False)
        return trial

    def get_trial(self, trial_id: str) -> Trial | None:
        trial = self.trials.get(trial_id)
        if trial is not None:
            self.trials.move_to_end(trial_id)
        return trial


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

    def add_trial(self, session: Session, trial: Trial) -> Trial:
        with self._lock:
            return session.add_trial(trial)

    def get_trial(
        self, session: Session, trial_id: str
    ) -> Trial | None:
        with self._lock:
            return session.get_trial(trial_id)

    def next_trial_number(self, session: Session) -> int:
        with self._lock:
            return len(session.trials) + 1

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()


store = SessionStore()
