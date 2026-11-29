"""Connection pooling."""

from app.db.legacy import legacy_connect_pool


def warm_pool(name):
    return legacy_connect_pool(name, size=8)
