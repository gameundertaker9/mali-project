@echo off
chcp 65001 > nul
echo 🐾 말리(Mali) LLM 대화 테스트 웹 UI를 시작합니다...
cd /d %~dp0
if exist .venv\Scripts\python.exe (
    .venv\Scripts\python.exe scripts\mali_chat_ui.py --open
) else (
    python scripts\mali_chat_ui.py --open
)
pause
