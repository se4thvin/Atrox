"""CSV export."""

from app.db.session import open_session


def export(path):
    with open_session("export") as session:
        return f"{path}:{session['name']}"
