#!/usr/bin/env python
"""Start both API and Frontend servers."""

import subprocess
import sys
import time
import os
from pathlib import Path

def start_servers():
    """Start API and Frontend servers in separate processes."""

    print("\n" + "="*60)
    print("🚀 Movie Recommendation System")
    print("="*60)
    print("\nStarting servers...\n")

    # Get project root
    project_root = Path(__file__).parent

    # Start API server
    print("📡 Starting API server on http://localhost:8888")
    api_process = subprocess.Popen(
        [sys.executable, "run_api.py"],
        cwd=project_root,
        creationflags=subprocess.CREATE_NEW_CONSOLE if sys.platform == "win32" else 0
    )

    # Give API time to start
    time.sleep(2)

    # Start Frontend server
    print("🌐 Starting Frontend server on http://localhost:3000")
    frontend_process = subprocess.Popen(
        [sys.executable, "server.py"],
        cwd=project_root / "frontend",
        creationflags=subprocess.CREATE_NEW_CONSOLE if sys.platform == "win32" else 0
    )

    print("\n" + "="*60)
    print("✅ Both servers are running!")
    print("="*60)
    print("\n📖 Open in browser: http://localhost:3000")
    print("📚 API docs: http://localhost:8888/docs")
    print("\n🛑 Close the terminal windows to stop servers\n")

    try:
        # Wait for both processes
        api_process.wait()
        frontend_process.wait()
    except KeyboardInterrupt:
        print("\n\n⏹️  Shutting down servers...")
        api_process.terminate()
        frontend_process.terminate()
        api_process.wait()
        frontend_process.wait()
        print("✓ Servers stopped")

if __name__ == "__main__":
    start_servers()
