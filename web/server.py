"""Local server: serves the page and creates a LiveKit access token."""

import json
import os
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dotenv import load_dotenv
from livekit import api

HERE = Path(__file__).resolve().parent
load_dotenv(HERE.parent / ".env")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        # Only these two paths are served, so .env is never exposed.
        if self.path == "/":
            self.reply((HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/token":
            token = (
                api.AccessToken()  # reads LIVEKIT_API_KEY / LIVEKIT_API_SECRET
                .with_identity(f"customer-{uuid.uuid4().hex[:8]}")
                .with_grants(api.VideoGrants(room_join=True, room=f"shop-{uuid.uuid4().hex[:8]}"))
                .to_jwt()
            )
            data = {"url": os.environ["LIVEKIT_URL"], "token": token}
            self.reply(json.dumps(data).encode(), "application/json")
        else:
            self.send_error(404)

    def reply(self, body: bytes, content_type: str):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    print("Open http://localhost:8000")
    ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
