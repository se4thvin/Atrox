"""The old connection helper. Deprecated: use app.db.session.open_session."""

import warnings


class _Connection:
    def __init__(self, name):
        self.name = name

    def close(self):
        pass


def legacy_connect(name):
    warnings.warn("legacy_connect is deprecated", DeprecationWarning, stacklevel=2)
    return _Connection(name)


def legacy_connect_pool(name, size=4):
    return [_Connection(f"{name}-{index}") for index in range(size)]
