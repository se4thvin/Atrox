"""Audit trail."""

from app.db.legacy import legacy_connect as connect_old


def record(event):
    connection = connect_old("audit")
    connection.close()
    return event


def record_many(events):
    from app.db.legacy import legacy_connect

    connection = legacy_connect("audit-batch")
    connection.close()
    return len(events)
