@echo off
echo Starting NeuroTwin Web Application...
echo.

echo Setting up backend...
cd backend
if not exist venv (
    echo Creating virtual environment...
    python -m venv venv
)
call venv\Scripts\activate
pip install -r requirements.txt
echo Starting Flask backend on port 5000...
start cmd /k "python app.py"

echo.
echo Setting up frontend...
cd ../frontend
npm install
echo Starting React frontend on port 3000...
start cmd /k "npm start"

echo.
echo NeuroTwin is starting up!
echo - Backend: http://localhost:5000
echo - Frontend: http://localhost:3000
echo.
echo Press any key to exit...
pause > nul