@echo off
setlocal EnableExtensions

REM ============================================================
REM  酒店订单退订预测模型 — 一键启动
REM  文件编码：UTF-8（带 BOM），控制台：UTF-8 (chcp 65001)
REM ============================================================

chcp 65001 >nul 2>&1
cd /d "%~dp0"

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

echo.
echo ========================================
echo   酒店订单退订预测模型 — 一键运行
echo ========================================
echo.
echo [信息] 工作目录: %CD%
echo.

REM 查找 Python 3.9~3.13（跳过损坏的 py 默认项）
set "PY_EXE="
python -c "import sys; v=sys.version_info; assert (3,9)<=v[:2]<=(3,13)" >nul 2>&1 && set "PY_EXE=python"
if not defined PY_EXE (
    for %%V in (3.13 3.12 3.11 3.10 3.9) do (
        if not defined PY_EXE (
            py -%%V -c "import sys" >nul 2>&1 && set "PY_EXE=py -%%V"
        )
    )
)
if not defined PY_EXE (
    echo [错误] 未找到可用的 Python 3.9~3.13。
    echo        请安装 Python 并勾选「添加到 PATH」，或修复 py 启动器指向的版本。
    echo.
    pause
    exit /b 1
)

echo [信息] Python 命令: %PY_EXE%
%PY_EXE% --version
echo.

REM 依赖检查（缺少则自动安装）
echo [步骤] 检查依赖包...
%PY_EXE% -m pip show pandas >nul 2>&1
if errorlevel 1 (
    echo [信息] 正在安装 requirements.txt ...
    %PY_EXE% -m pip install -r "%~dp0requirements.txt" -i https://pypi.tuna.tsinghua.edu.cn/simple
    if errorlevel 1 (
        echo [警告] 清华镜像失败，尝试默认 PyPI 源...
        %PY_EXE% -m pip install -r "%~dp0requirements.txt"
    )
    if errorlevel 1 (
        echo [错误] 依赖安装失败，请检查网络后重试。
        pause
        exit /b 1
    )
) else (
    echo [信息] 主要依赖已就绪，跳过安装。
)
echo.

REM 执行完整流水线
echo [步骤] 开始执行 run_all.py ...
echo.
%PY_EXE% "%~dp0run_all.py"
set "EXIT_CODE=%ERRORLEVEL%"

echo.
if "%EXIT_CODE%"=="0" (
    echo ========================================
    echo   运行完成
    echo   便携查看: 成果汇总\  （图表+报告，单层目录）
    echo   详细日志: outputs\logs\running_log.txt
    echo ========================================
) else (
    echo ========================================
    echo   运行失败，错误码: %EXIT_CODE%
    echo   请查看 outputs\logs\running_log.txt
    echo ========================================
)
echo.
pause
exit /b %EXIT_CODE%
