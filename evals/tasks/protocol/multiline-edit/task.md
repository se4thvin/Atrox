In `report.py`, the function `render` is only a stub that raises `NotImplementedError`. Edit the file so that `render` becomes exactly this:

```python
def render(rows):
    """Render ``rows`` as text."""
    lines = []
    for key, value in rows:
        if re.fullmatch(r"\d+\.\d{2}", str(value)):
            value = f"${value}"
        lines.append(f'"{key}":\t{value}\n')
    header = "{\"report\": [%d rows]}\n" % len(lines)
    return header + "".join(lines) + "-" * 8 + "\n"
```

Do not change `slug`, `total` or anything else in the file. Afterwards, check that `python3 -c "import report"` works.
