"""Seeds a development database."""

from app.db.legacy import legacy_connect

legacy_connect("seed").close()
