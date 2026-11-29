The function `legacy_connect` (defined in `src/app/db/legacy.py`) is deprecated and we need to know who still uses it.

Find every Python file under `src/` that calls `legacy_connect`. Write their paths, relative to the workspace root (for example `src/app/main.py`), one per line and sorted alphabetically, to `callers.txt`.

Do not list the file that defines the function, files outside `src/`, or files that only use the different function `legacy_connect_pool`.
