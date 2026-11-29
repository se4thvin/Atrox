"""User accounts."""

from app.db.session import open_session


def rename(user_id, name):
    with open_session("users") as session:
        session[user_id] = name
        return session
