@echo off
chcp 65001 >nul
cd /d "D:\Desktop\homework"
echo 正在启动 琼州智眸 (HTML5 UP Dimension 动态海事识别系统)...
echo 启动完成后将自动在浏览器打开 http://127.0.0.1:8000
D:\miniconda3\envs\samgeo\python.exe "D:\Desktop\homework\web_dimension\server.py"
pause
