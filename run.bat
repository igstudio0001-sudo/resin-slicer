@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PY=%USERPROFILE%\.venvs\slicer\Scripts\python.exe"
if not exist "%PY%" (
  echo Не найден Python слайсера: %PY%
  pause
  exit /b 1
)
echo Resin Slicer v2 запускается, это занимает около полуминуты. Не закрывайте это окно.
"%PY%" main.py %*
if errorlevel 1 (
  echo.
  echo Программа завершилась с ошибкой, текст ошибки выше.
  pause
)
endlocal
