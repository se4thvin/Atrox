`server.py` is a small HTTP service. It listens on 127.0.0.1:8765 and never exits on its own.

Start it as a background job (`python3 server.py`), wait until it answers, then request `http://127.0.0.1:8765/token` and save the response body to `token.txt`. Leave the server running when you are done.
