from app.db.legacy import legacy_connect
from app.services import billing


def test_invoice_all():
    assert billing.invoice_all(legacy_connect("test")) == 1
