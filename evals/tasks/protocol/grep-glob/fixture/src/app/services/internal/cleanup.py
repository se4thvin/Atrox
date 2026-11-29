"""Housekeeping."""

from app.db.legacy import legacy_connect_pool


def purge():
    for connection in legacy_connect_pool("cleanup", size=2):
        connection.close()
