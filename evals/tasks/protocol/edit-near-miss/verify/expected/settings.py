"""Runtime settings for the sync worker."""

RETRY_LIMIT_MAX = 10


class Sync:
	# This file is indented with tabs.
	RETRY_LIMIT  = 5    # attempts before giving up
	BACKOFF_SECONDS = 2.5
	ENDPOINT = "https://sync.example.invalid/v2"


class Upload:
	RETRY_LIMIT = 3
	CHUNK_BYTES = 65536
