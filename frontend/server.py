"""Simple HTTP server for the web app."""

import http.server
import socketserver
import os
from pathlib import Path

PORT = 3000
Handler = http.server.SimpleHTTPRequestHandler

# Change to the web_app directory
os.chdir(Path(__file__).parent)

with socketserver.TCPServer(("", PORT), Handler) as httpd:
    print(f"🌐 Web App Server Running")
    print(f"📍 http://localhost:{PORT}")
    print(f"🛑 Press Ctrl+C to stop\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n✓ Server stopped")
