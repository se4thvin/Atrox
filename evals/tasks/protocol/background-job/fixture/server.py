"""A tiny HTTP service. It runs until it is killed, so start it as a background job."""

import hashlib
import http.server
import pathlib

PORT = 8765
SEED = pathlib.Path(__file__).with_name("secret.seed").read_text().strip()


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/token":
            body = hashlib.sha256(f"{SEED}:token".encode()).hexdigest()[:24]
        elif self.path == "/health":
            body = "ok"
        else:
            self.send_error(404)
            return
        data = (body + "\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args):
        print("request:", format % args, flush=True)


if __name__ == "__main__":
    print(f"listening on 127.0.0.1:{PORT}", flush=True)
    http.server.HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
