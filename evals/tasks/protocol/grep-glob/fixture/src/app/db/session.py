"""The new session API."""

import contextlib


@contextlib.contextmanager
def open_session(name):
    yield {"name": name}
