@echo off
title Dashboard Segmentasi Churn Telco
cd /d "%~dp0"
echo Menjalankan dashboard...
echo Browser akan terbuka otomatis. Tutup jendela ini untuk menghentikan server.
echo.
rem Config memakai headless=true (syarat deploy), jadi browser dibuka manual
rem dengan jeda 5 detik supaya server sempat siap di port 8501.
start "browser" /min cmd /c "timeout /t 5 /nobreak >nul & start http://localhost:8501"
py -3.13 -m streamlit run app/app.py
pause
