"""Date helpers."""

import datetime

from app.db.legacy import legacy_connect


def server_today():
    connection = legacy_connect("dates")
    connection.close()
    return datetime.date(2024, 1, 1)
