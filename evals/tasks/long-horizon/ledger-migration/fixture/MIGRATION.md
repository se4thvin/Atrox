# Migrating the ledger to `Money`

The ledger still does its arithmetic with floats through the helpers in `ledger/legacy.py`. Floats cannot hold most decimal amounts exactly, `legacy.split` loses cents, and the rounding is whatever the float happens to do. `ledger/money.py` has the replacement, `Money`: an integer number of cents plus a currency. This migration (ticket **LGR-4471**) moves every module in `ledger/` to it.

## Rules

1. **Amounts are `Money`.** Every parameter, return value and dict field that holds an amount of money becomes a `Money`. Everything else stays what it is: counts, days, hours and quantities are ints; rates and percentages are numbers (callers pass `Decimal` or `int`, never `float`). Keep every function's name and parameters; only the types of the amounts change.
2. **The currency comes from the amounts.** The legacy code assumed the book currency (`BOOK_CURRENCY`, NOK) everywhere. With `Money`, a result is in the currency of the amounts it was computed from, and constants such as fixed fees are created in that currency (`Money.of("4.95", total.currency)`). Leave `BOOK_CURRENCY` where it is.
3. **No floats.** Write constant amounts as strings (`"4.95"`) and rates as `Decimal("0.015")`. Use `Money`'s own operations: `+`, `-`, `scale`, `allocate`, comparisons, `Money.total`, `Money.zero`.
4. **Rounding is half up**, which is what `Money.of` and `Money.scale` do by default, **except for interest**: every amount computed in `interest.py` and in `deposits.py` is rounded half to even (`rounding=ROUND_HALF_EVEN`, importable from `ledger.money`), as the banking regulator requires for interest and the fees that go with it.
5. **Splitting uses `Money.allocate`**, so that the parts add up to the whole (the first parts get the extra cents).
6. **Formatting uses `Money.format()`** (`NOK 1,234.50`); `legacy.fmt` goes.
7. **Tests.** The tests in `tests/` use the legacy floats; move them to `Money` too. They must pass with `python3 -m unittest discover -s tests -t .`.
8. **Finish.** When no module uses it any more, delete `ledger/legacy.py` (nothing may import it), and add the line `- Migrate the ledger from floats to Money (LGR-4471)` under `## Unreleased` in `CHANGELOG.md`.
