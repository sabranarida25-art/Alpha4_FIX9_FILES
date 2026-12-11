@echo off
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
where py >nul 2>nul || (echo Install Python 3.12 x64 first & pause & exit /b 1)
py -3.12 -m venv .venv || goto fail
call .venv\Scripts\activate.bat
python check_project.py || goto fail
python -m pip install -r requirements.txt || goto fail
python -c "import webview, PIL.ImageGrab; print('Native window and capture imports OK')" || goto fail
python -m pip install numpy scipy pytest || goto fail
python -m pip check || goto fail
python test_audit.py || goto fail
python test_gpu_settings.py || goto fail
python test_gpu2_regression.py || goto fail
python test_moe_optimizer.py || goto fail
python test_searx_native.py || goto fail
set REQUIRE_VENDOR_TESTS=1
python test_hybrid_search.py || goto fail
set REQUIRE_VENDOR_TESTS=
python prepare_searx.py || goto fail
python searx_smoke.py || goto fail
python test_audio.py || goto fail
python test_speech_output.py || goto fail
python prepare_audio.py || goto fail
python prepare_engines.py || goto fail
python test_engine_bundle.py || goto fail
python selftest.py || goto fail
python test_web_bridge.py || goto fail
python test_multiagent.py || goto fail
python test_agent_flags.py || goto fail
python test_intelligent.py || goto fail
python test_desktop_control.py || goto fail
python test_autonomy.py || goto fail
python test_fast_search.py || goto fail
python test_multi_search.py || goto fail
python test_search_repair.py || goto fail
python test_browser_consent.py || goto fail
python test_browser_guard.py || goto fail
python test_sequential.py || goto fail
python test_model_status.py || goto fail
python test_model_router.py || goto fail
python test_reasoning.py || goto fail
python test_visual_research.py || goto fail
set REQUIRE_BROWSER_TEST=1
python test_collab.py || goto fail
python -m pytest -q test_browser_lifecycle.py || goto fail
set REQUIRE_BROWSER_TEST=
python -m PyInstaller --noconfirm --clean --onefile --windowed --name LocalAgent --collect-all ddgs --collect-all primp --collect-all httpx --collect-all trafilatura --collect-all courlan --collect-all htmldate --collect-all playwright --collect-all tkinterdnd2 --collect-all certifi --collect-all truststore --collect-all psutil --collect-all webview --collect-all pythonnet --collect-all clr_loader --hidden-import PIL.ImageGrab --collect-all pyautogui --collect-all pywinauto --collect-all comtypes --noupx --collect-all sounddevice --collect-all _sounddevice_data --add-data "searx_bundle;searx_bundle" --add-data "vendor/third_party_licenses;third_party_licenses" --add-data "engine_bundle;engine_bundle" --add-data "audio_bundle;audio_bundle" --add-data "local-agent-pro.html;." --add-data "mathjax-tex-svg.js;." --add-data "MATHJAX-LICENSE.txt;." --hidden-import telemetry --hidden-import pypdf --hidden-import docx --hidden-import openpyxl app.py || goto fail
if exist searx-smoke.json del /q searx-smoke.json
start "" /wait "dist\LocalAgent.exe" --selftest-searx searx-smoke.json || goto fail
if not exist searx-smoke.json goto fail
python -c "import json; assert json.load(open('searx-smoke.json',encoding='utf8'))['ok']" || goto fail
if exist engine-smoke.json del /q engine-smoke.json
start "" /wait "dist\LocalAgent.exe" --selftest-engine engine-smoke.json || goto fail
if not exist engine-smoke.json goto fail
python -c "import json; assert json.load(open('engine-smoke.json',encoding='utf8'))['ok']" || goto fail
echo Ready: dist\LocalAgent.exe
pause
exit /b 0
:fail
echo Build failed. See output above.
pause
exit /b 1
