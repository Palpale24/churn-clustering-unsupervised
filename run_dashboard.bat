@echo off
title Dashboard Segmentasi Churn Telco
cd /d "%~dp0"
echo Menjalankan dashboard...
echo Browser akan terbuka otomatis. Tutup jendela ini untuk menghentikan server.
echo.
py -3.13 -m streamlit run app/app.py
pause
