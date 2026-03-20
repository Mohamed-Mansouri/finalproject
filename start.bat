@echo off
REM Start both API and Frontend servers on Windows

echo.
echo ============================================================
echo  Movie Recommendation System
echo ============================================================
echo.
echo Starting servers...
echo.

REM Start API in new window
echo Starting API server on http://localhost:8888
start "API Server" cmd /k python run_api.py

timeout /t 2 /nobreak

REM Start Frontend in new window
echo Starting Frontend server on http://localhost:3000
start "Frontend Server" cmd /k cd frontend ^& python server.py

echo.
echo ============================================================
echo  Both servers are running!
echo ============================================================
echo.
echo Open in browser: http://localhost:3000
echo API docs: http://localhost:8888/docs
echo.
echo Close the terminal windows to stop servers
echo.

pause
