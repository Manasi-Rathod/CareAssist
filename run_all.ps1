Start-Process -NoNewWindow -FilePath powershell -ArgumentList '-NoExit','-Command','python -m uvicorn backend.main:app --reload --port 8000'
Start-Process -NoNewWindow -FilePath powershell -ArgumentList '-NoExit','-Command','streamlit run frontend/app.py'
