#!/bin/bash

echo ""
echo "============================================================"
echo "  Movie Recommendation System"
echo "============================================================"
echo ""
echo "Starting servers..."
echo ""

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# Start API server in background
echo "📡 Starting API server on http://localhost:8888"
cd "$SCRIPT_DIR"
python run_api.py &
API_PID=$!

# Give API time to start
sleep 2

# Start Frontend server in background
echo "🌐 Starting Frontend server on http://localhost:3000"
cd "$SCRIPT_DIR/frontend"
python server.py &
FRONTEND_PID=$!

echo ""
echo "============================================================"
echo "  ✅ Both servers are running!"
echo "============================================================"
echo ""
echo "📖 Open in browser: http://localhost:3000"
echo "📚 API docs: http://localhost:8888/docs"
echo ""
echo "To stop servers, press Ctrl+C"
echo ""

# Wait for processes
wait $API_PID $FRONTEND_PID

echo ""
echo "✓ Servers stopped"
