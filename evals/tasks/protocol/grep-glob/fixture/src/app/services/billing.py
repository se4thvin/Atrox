"""Invoices."""

from app.db import legacy


def invoice_all(connection, dry_run=False):
    return 0 if dry_run else 1


def nightly():
    connection = legacy.legacy_connect("billing-nightly")
    return invoice_all(connection)
