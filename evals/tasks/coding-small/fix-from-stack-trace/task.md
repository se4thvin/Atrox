The nightly order report crashes. This is what `python3 -m inventory.report data/orders.json` prints:

```
Traceback (most recent call last):
  File "<frozen runpy>", line 198, in _run_module_as_main
  File "<frozen runpy>", line 88, in _run_code
  File "/workspace/inventory/report.py", line 30, in <module>
    sys.exit(main())
             ^^^^^^
  File "/workspace/inventory/report.py", line 22, in main
    rows = build_report(orders)
           ^^^^^^^^^^^^^^^^^^^^
  File "/workspace/inventory/report.py", line 14, in build_report
    return [(order["id"], order["customer"]["name"], order_total(order)) for order in orders]
                                                     ^^^^^^^^^^^^^^^^^^
  File "/workspace/inventory/pricing.py", line 19, in order_total
    return round(subtotal * (1 - discount_rate(order["customer"])), 2)
                                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/workspace/inventory/pricing.py", line 8, in discount_rate
    return TIER_DISCOUNTS[customer["tier"]]
                          ~~~~~~~~^^^^^^^^
KeyError: 'tier'
```

Fix the bug in the code. The rule is: a customer without a tier, or with a tier that is not in `TIER_DISCOUNTS`, gets no discount (rate 0). Do not change `data/orders.json` or the rates of the existing tiers. When you are done the command must print the report for every order in `data/orders.json`.
