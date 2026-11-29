In `settings.py`, the sync worker must retry 5 times instead of 3: change `RETRY_LIMIT = 3` in the `Sync` class to 5.

Do not change the `Upload` class or anything else, and keep the file's formatting (indentation, spacing, comments) exactly as it is.
