"""Monthly reports."""

from app.db.pool import warm_pool


def monthly():
    return len(warm_pool("reports"))
