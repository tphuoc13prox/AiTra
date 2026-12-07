@echo off
rem AiTra labeler: double-click to label receipts in D:\AiTraData\real. Extra args are passed through.
set "ROOT=%~dp0..\.."
set "PYTHONPATH=%ROOT%\src"
"C:\Users\phanp\miniconda3\envs\aitra\python.exe" "%~dp0server.py" %*
pause
