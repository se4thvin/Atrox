"""Command line of the application."""

from app.db.legacy import legacy_connect
from app.services import billing


def run(argv):
    connection = legacy_connect("cli")
    try:
        return billing.invoice_all(connection, dry_run="--dry-run" in argv)
    finally:
        connection.close()
