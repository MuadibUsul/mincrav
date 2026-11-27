# MC-AutoStudio

本地 Minecraft 短片制作台。工作流程：构思故事 → 编辑分镜 → 串行渲染 → 预览和下载 MP4。

## 启动

1. 安装 Python 3.11+，运行 `python -m pip install -r requirements.txt`。
2. 按 `runtime/*/README.txt` 放置 Blender、FFmpeg 和 FFprobe；需要 MC Bot 时，在 `backend/pipeline/bot_scripts` 运行 `npm ci` 并准备 Node。
3. 运行 `start.bat`，或在项目根目录运行 `python -m uvicorn backend.main:app --host 127.0.0.1 --port 8765`。
4. 打开 `http://127.0.0.1:8765`。

模型密钥可在页面“设置”中填写，保存到本机 `.env`；`config.json` 不保存密钥。旧版 `config.json` 中的密钥会在启动时自动迁移。留空密钥会保留原值，也可勾选清除。没有模型密钥时仍可使用离线分镜模板。

## 验证

在项目根目录运行 `python -m pytest -q`。`pytest.ini` 只收集 `tests/`，避免误运行内置 Blender 和 Node 依赖中的测试。

渲染任务由单个后台 worker 按提交顺序执行，最多等待 3 个任务。重启时未完成任务会标记为中断；需要重新提交。
