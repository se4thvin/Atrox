`linecount.py` is a small command-line tool (see `README.md`). Add an option `--ignore-blank`, with the short form `-b`:

- with the option, lines that are empty or contain only whitespace are not counted, neither in the per-file counts nor in the total printed by `--total`;
- the option appears in `--help` with a short description;
- without the option the output stays exactly as it is now.

Try it on the files in `samples/` when you are done.
