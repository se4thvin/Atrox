"""Money: an amount of one currency, kept as an integer number of cents.

This is the new money type of the ledger (see ``MIGRATION.md``). It never uses
floats. Amounts of different currencies cannot be mixed: adding, subtracting or
comparing them raises :class:`CurrencyMismatch`.

>>> Money.of("19.99", "NOK") + Money.of("0.01", "NOK")
Money(cents=2000, currency='NOK')
>>> Money.of("10.00", "EUR").allocate(3)
[Money(cents=334, currency='EUR'), Money(cents=333, currency='EUR'), Money(cents=333, currency='EUR')]
>>> Money.of("1234.5", "NOK").format()
'NOK 1,234.50'
"""

from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal

__all__ = ["ROUND_HALF_EVEN", "ROUND_HALF_UP", "CurrencyMismatch", "Money"]

_CENT = Decimal("0.01")


class CurrencyMismatch(ValueError):
    """Two amounts of different currencies were combined."""


def _to_decimal(value):
    if isinstance(value, float):
        raise TypeError("Money does not take floats; pass a str, int or Decimal")
    return Decimal(str(value)) if not isinstance(value, Decimal) else value


@dataclass(frozen=True)
class Money:
    """An amount of money.

    Attributes:
        cents: The amount in cents (hundredths of the currency unit).
        currency: The ISO 4217 code, for example ``NOK`` or ``EUR``.
    """

    cents: int
    currency: str

    def __post_init__(self):
        if not isinstance(self.cents, int) or isinstance(self.cents, bool):
            raise TypeError("cents must be an int")
        if not (isinstance(self.currency, str) and len(self.currency) == 3 and self.currency.isupper()):
            raise ValueError(f"not a currency code: {self.currency!r}")

    # --- construction ---------------------------------------------------------------

    @classmethod
    def of(cls, amount, currency, rounding=ROUND_HALF_UP):
        """Return the amount ``amount`` (str, int or Decimal; not float) in ``currency``."""
        cents = (_to_decimal(amount) / _CENT).quantize(Decimal(1), rounding=rounding)
        return cls(int(cents), currency)

    @classmethod
    def zero(cls, currency):
        """Return nothing of ``currency``."""
        return cls(0, currency)

    @classmethod
    def total(cls, amounts, currency):
        """Return the sum of ``amounts`` (all in ``currency``); zero if there are none."""
        result = cls.zero(currency)
        for amount in amounts:
            result = result + amount
        return result

    # --- reading ----------------------------------------------------------------------

    @property
    def amount(self):
        """The amount as a Decimal with two decimals."""
        return (Decimal(self.cents) * _CENT).quantize(_CENT)

    def is_zero(self):
        """Whether the amount is zero."""
        return self.cents == 0

    def format(self):
        """Return the amount for people: ``NOK 1,234.50``, ``EUR -3.10``."""
        return f"{self.currency} {self.amount:,.2f}"

    # --- arithmetic -------------------------------------------------------------------

    def _check(self, other):
        if not isinstance(other, Money):
            raise TypeError(f"expected Money, got {type(other).__name__}")
        if other.currency != self.currency:
            raise CurrencyMismatch(f"{self.currency} and {other.currency}")

    def __add__(self, other):
        self._check(other)
        return Money(self.cents + other.cents, self.currency)

    def __sub__(self, other):
        self._check(other)
        return Money(self.cents - other.cents, self.currency)

    def __neg__(self):
        return Money(-self.cents, self.currency)

    def scale(self, factor, rounding=ROUND_HALF_UP):
        """Return the amount times ``factor`` (int, str or Decimal), rounded to cents.

        Rounds half up unless ``rounding`` says otherwise (``ROUND_HALF_EVEN``).
        """
        cents = (Decimal(self.cents) * _to_decimal(factor)).quantize(Decimal(1), rounding=rounding)
        return Money(int(cents), self.currency)

    def allocate(self, parts):
        """Split the amount into ``parts`` amounts that add up to it exactly.

        Every part gets the same number of cents; the cents left over go to the
        first parts, one each.
        """
        if not isinstance(parts, int) or parts < 1:
            raise ValueError("parts must be a positive int")
        base, left = divmod(self.cents, parts)
        return [Money(base + (1 if index < left else 0), self.currency) for index in range(parts)]

    # --- comparison -------------------------------------------------------------------

    def __lt__(self, other):
        self._check(other)
        return self.cents < other.cents

    def __le__(self, other):
        self._check(other)
        return self.cents <= other.cents

    def __gt__(self, other):
        self._check(other)
        return self.cents > other.cents

    def __ge__(self, other):
        self._check(other)
        return self.cents >= other.cents
