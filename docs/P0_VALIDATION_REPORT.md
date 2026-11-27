# AI-Native Voxel Animation Studio — P0 Vertical Slice Validation Report

- **Source Master Plan**: `doc://products/voxel-animation-studio/prd/engineering-master-plan` (`doc_01M84VDKTADPMG0007H6JSYMQX`, v1.0)
- **Workspace**: `e:\Codes\mincrav`
- **Validation Date (UTC)**: `2026-11-25`
- **Target Phase**: `P0 — 最小确定性垂直切片 (P0-01 .. P0-10)` + `HKUDS/CLI-Anything` 架构评估与集成

---

## 1. 状态标记说明（遵循主计划 §16.2 证据与状态纪律）

- `DECIDED`：架构契约或实现取舍已明确锁定。
- `IMPLEMENTED`：代码、Schema、资产或配置已在仓库落盘。
- `VERIFIED`：已通过自动化单测或真实无头 Blender + FFmpeg 硬件执行验证，附具体日志、哈希与耗时证据。
- `DEFERRED`：按主计划路线图归属 P1–P4 阶段，本轮不提前越界扩写。
- `REJECTED`：经源码审查与 ADR 约束比对后明确拒绝的方案。

---

## 2. 运行时与硬件锁定基线（`P0-01` — `VERIFIED`）

所有外部二进制严格通过便携目录 `./runtime/` 调用，零依赖系统全局 `PATH`：

| 组件 | 路径 | 实测版本 | 状态 |
| :--- | :--- | :--- | :--- |
| Host OS / Python | Windows x64 / Host Python | `Python 3.10.6` | `VERIFIED` |
| Portable Blender | `runtime/blender/blender.exe` | `Blender 5.3.0` | `VERIFIED` |
| Portable FFmpeg | `runtime/ffmpeg/ffmpeg.exe` | `ffmpeg 6.1.1-essentials_build` | `VERIFIED` |
| Portable FFprobe | `runtime/ffmpeg/ffprobe.exe` | `ffprobe 6.1.1-essentials_build` | `VERIFIED` |
| Portable Node.js | `runtime/node/node.exe` | `Node.js v24.15.0` | `VERIFIED` |

验证命令：

```powershell
python runtime/check_runtime.py
```

### Blender 5.3.0 关键兼容性适配（`IMPLEMENTED` & `VERIFIED`）
1. **Slotted Actions API**：Blender 5.x 移除了 `bpy.types.Action.fcurves` 顶层属性，曲线改为存储在 `action.layers[0].strips[0].channelbag(slot, ensure=True).fcurves`，且 NLA Strip 需显式绑定 `strip.action_slot = action.slots[0]`。`backend/ber/executor.py` 与 `backend/blender_scripts/render_scene.py` 均已实现 Blender 4.2 LTS / 5.x 双兼容封装。
2. **Media Type 分离**：视频直出模式需先设置 `scene.render.image_settings.media_type = "VIDEO"` 才能启用 `"FFMPEG"`；P0 主链路严格遵循主计划 **ADR-008**，先渲染 PNG 序列帧（`media_type = "IMAGE"`, `file_format = "PNG"`），再由便携 `ffmpeg.exe` 合成 `film.mp4` 与 `preview.mp4`。

---

## 3. `HKUDS/CLI-Anything` (`cli-anything-blender`) 评估与集成决策

我们对 `cli_anything_blender-1.0.0` 的真实源码包进行了完整拆包审查，结论如下：

| 评估维度 | 审查发现 | 工程决策 | 状态 |
| :--- | :--- | :--- | :--- |
| 底层 Blender 执行器 (`bpy_gen.py`) | 仅支持生成基础几何体（Cube/Sphere/Cylinder），不支持外部 `.blend` 资产 Append、不支持 `voxel_humanoid_v1` 骨骼绑定与 NLA 动作混合；使用 `shutil.which("blender")` 依赖全局环境变量；且通过未转义字符串拼接生成任意 Python 脚本。 | **拒绝直接引入底层代码生成器**：违反主计划 **ADR-010**（严禁生成或执行任意 Python 字符串）与便携运行时约束。底层执行坚持使用受控 `ShotBuildManifest` + `backend/ber/executor.py`。 | `REJECTED` |
| Agent-Native CLI Harness 模式 (`--json` + `Session` Undo/Redo + 原子化编辑子命令) | 每个子命令原生支持 `--json` 结构化输出供 AI Agent 零歧义解析，并维护持久化会话快照栈（`undo` / `redo` / `session status`）与单镜头原子指令（如 `shot set-camera`）。 | **采纳并原生集成至 `backend/cli/vas.py`**：基于 VSDL `0.1.0`、`SceneCompiler` 与 `BERWorker` 实现了完整的 Agent-Native CLI。 | `IMPLEMENTED` & `VERIFIED` |

已交付 CLI 命令集（`python -m backend.cli.vas`）：
- `vas [--json] schema export --out schemas`
- `vas [--json] validate <scene.vsdl.yaml>`
- `vas [--json] compile <scene.vsdl.yaml> --out <dir>`
- `vas [--json] build <scene.vsdl.yaml> --out <dir> [--preview]`
- `vas [--json] shot list --project <scene.vsdl.yaml>`
- `vas [--json] shot set-camera --project <scene.vsdl.yaml> --shot <id> [--pos x,y,z] [--look-at x,y,z] [--fov deg]`
- `vas [--json] undo --project <scene.vsdl.yaml>` / `vas [--json] redo --project <scene.vsdl.yaml>` / `vas [--json] session status --project <scene.vsdl.yaml>`

---

## 4. P0 任务逐项验收矩阵（`P0-01` .. `P0-10`）

| 任务编号 | 目标摘要 | 核心交付物 | 状态 | 验证证据 |
| :--- | :--- | :--- | :--- | :--- |
| `P0-01` | 仓库骨架、运行时锁定与 CI 基础校验 | `schemas/`, `assets/`, `backend/vsdl/`, `backend/compiler/`, `backend/ber/`, `backend/cli/`, `examples/vertical-slice/` | `VERIFIED` | `python runtime/check_runtime.py` 退出码 `0` |
| `P0-02` | 代码质量与静态契约基线 | Pydantic v2 严格 Schema (`extra="forbid"`) + JSON Schema 导出 | `VERIFIED` | `schemas/vsdl-0.1.schema.json`, `schemas/asset-manifest.schema.json` |
| `P0-03` | 自有体素资产包、骨骼规范与 SHA-256 注册表 | `boy_explorer_001.blend`, `ranger_002.blend`, `cabin_wood_001.blend`, `assets/registry/index.json` | `VERIFIED` | CC0-1.0 原创程序化资产，`voxel_humanoid_v1` 12 骨骼刚体父子级绑定（零方块拉伸形变），含铰链红门 `prop_front_door` 与室内红光 `Door_RedGlow_Light` |
| `P0-04` | 6 个标准动作 Clip 库与跨角色复用 | `assets/motions/catalog.json` (`idle`, `walk`, `turn`, `look_at`, `reach`, `open_door`) | `VERIFIED` | `test_cross_character_motion_reuse` 验证 `boy_explorer_001` 与 `ranger_002` 共享全部动作 Clip |
| `P0-05` | VSDL v0.1 核心契约与 JSON Schema 导出 | `backend/vsdl/models.py`, `examples/vertical-slice/scene.vsdl.yaml` | `VERIFIED` | 支持 `asset://...@1.0.0` URI、语义锚点 `front_door` / `door_handle`、镜头参数、动作序列与音频轨 |
| `P0-06` | Scene Compiler 最小闭环与确定性 `shot_hash` | `backend/compiler/scene_compiler.py` | `VERIFIED` | 产出 `project.lock.json`, `timeline_ir.json`, `build_manifest.json`；执行 SHA-256 资产校验、跨镜头连续性检查与 `1e-4` 浮点量化哈希 |
| `P0-07` | Headless Blender Runner 进程隔离、沙箱与 `.blend` 落盘 | `backend/ber/executor.py`, `backend/ber/worker.py` | `VERIFIED` | 严格校验只读 `./assets/` 边界（`test_ber_sandbox_rejects_external_asset_path`）；每镜头独立无头子进程，落盘可编辑 `shots/shot_XXX.blend`（含 `vsdl_instance_id` 自定义属性）与 `shot_XXX.inspection.json` |
| `P0-08` | PNG 序列帧断点续渲与 FFmpeg 音画合成 | `backend/ber/worker.py` | `VERIFIED` | 按帧跳过已存在且非空 `frame_XXXX.png`；FFmpeg 合成 `film.mp4`、`preview.mp4`，混入脚步/推门 Foley SFX 与循环裁剪 BGM |
| `P0-09` | 技术 QA 确定性门禁与审计日志 | `qa_report.json`, `render_report.json`, `license_manifest.json`, `audit_events.jsonl` | `VERIFIED` | 校验期望帧数 = 实际 PNG 数、中间帧平均亮度防黑屏/过曝、丢失贴图数 = `0`、`ffprobe` 校验最终 `h264` 帧数 `360/360` |
| `P0-10` | 15 秒垂直切片全量跑通 + 单改 Shot 2 局部增量重算证明 | `output/p0_vertical_slice/` | `VERIFIED` | 见第 5 节实测数据 |

---

## 5. 15 秒垂直切片与 `P0-10` 增量缓存实测证据

### 5.1 场景规格（`examples/vertical-slice/scene.vsdl.yaml`）
- **项目 ID**：`red_door_p0_slice`（《红门》P0 15 秒前导垂直切片，完全不调用 LLM）
- **画幅 / 帧率 / 总帧数**：`540x960`（9:16 竖屏），`24 FPS`，`360 帧`（`15.0s`）
- **分镜设计**：
  - `shot_001`（`0–120` 帧，`5.0s`）：雨夜木屋前景跟拍，`boy_explorer_001` 沿石板路走向暖光门廊（`walk`）。
  - `shot_002`（`120–240` 帧，`5.0s`）：中近景越肩镜头，男孩抬头注视红门并伸手握住黄铜门把（`look_at` → `reach`）。
  - `shot_003`（`240–360` 帧，`5.0s`）：男孩推开铰链红门（`open_door`），门扇旋转 72° 同时门内暗红点光源平滑点亮。

### 5.2 Run 1（冷启动全量构建）与 Run 2（仅修改 `shot_002` 相机）对比

操作序列：
```powershell
# Run 1: 全量冷启动构建
python -m backend.cli.vas --json build examples/vertical-slice/scene.vsdl.yaml --out output/p0_vertical_slice --preview

# 使用 Agent CLI 原子修改 Shot 2 机位与 FOV（自动记录 Undo 快照）
Copy-Item examples/vertical-slice/scene.vsdl.yaml output/p0_vertical_slice/edited_shot2.vsdl.yaml
python -m backend.cli.vas --json shot set-camera --project output/p0_vertical_slice/edited_shot2.vsdl.yaml --shot shot_002 --pos "1.75,-2.85,1.68" --fov 42.0

# Run 2: 增量重算构建
python -m backend.cli.vas --json build output/p0_vertical_slice/edited_shot2.vsdl.yaml --out output/p0_vertical_slice --preview
```

实测哈希与耗时结果（摘自 `output/p0_vertical_slice/render_report.json` 与 `audit_events.jsonl`）：

| 镜头 ID | Run 1 `shot_hash` | Run 1 耗时 | Run 2 `shot_hash` | Run 2 状态 | Run 2 耗时 | `.blend` / PNG 重建 |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| `shot_001` | `698d51cab594...a61e721f8` | `51.156s` | `698d51cab594...a61e721f8` | `CACHE_HIT` | **`0.000s`** | 否（直接复用） |
| `shot_002` | `7ceeae16fca6...3543c0c178` | `41.703s` | `e313a710b25d...0c8be22e` | `CACHE_MISS` | **`36.719s`** | 是（仅重渲本镜头） |
| `shot_003` | `e5db01c4f7cd...3ad6ac01` | `54.313s` | `e5db01c4f7cd...3ad6ac01` | `CACHE_HIT` | **`0.000s`** | 否（直接复用） |

- **单帧渲染中位耗时**：`0.281s / frame`（Blender 5.3.0 EEVEE, 540×960, 24 samples, AgX Base Contrast）
- **局部重算节省 GPU 时间**：免除 `shot_001` + `shot_003` 共 `105.469s` 渲染开销（节省 **74.2%** 镜头构建耗时）。

### 5.3 技术 QA 门禁结果（`output/p0_vertical_slice/qa_report.json`）
- `qa_passed`: **`true`**（10/10 检查项全绿）
  - `shot_001`: `expected=120, actual=120`, `mean_luma=46.09`, `meshes=46, tris=552, missing_tex=0`
  - `shot_002`: `expected=120, actual=120`, `mean_luma=54.11`, `meshes=46, tris=552, missing_tex=0`
  - `shot_003`: `expected=120, actual=120`, `mean_luma=74.41`（门开红光亮起，亮度符合剧情递进）, `meshes=46, tris=552, missing_tex=0`
  - `QA_FINAL_MP4_PROBE`: `codec=h264, res=540x960, frames=360/360`, `film_mp4_bytes=2,106,577`
  - `license_manifest.json`: `all_commercial_safe=true` (`CC0-1.0`)

---

## 6. 自动化测试与向后兼容验证（`VERIFIED`）

在不破坏原有 V1.0/V2.0 混合管线的前提下，新增 `tests/test_vsdl_p0.py`（14 项针对 Schema、SHA-256 锁、跨角色骨骼动作复用、`shot_hash` 局部失效、BER 沙箱越界拦截、Agent CLI `--json` Undo/Redo 及真实无头 Blender 双镜头增量重渲的自动化测试）。

运行命令：
```powershell
python -m pytest tests/ -q
# 实测结果：102 passed in 24.05s (退出码 0，100% 通过)
```

---

## 7. 下一阶段（P1）推进就绪项（`DEFERRED` 至 P1）

P0 确定性底座已全部跑通并锁定证据，具备直接进入主计划 **§12.2 P1 — 场景编译器、资产工厂与动作系统完善** 的工程条件：
1. 扩展完整编译器诊断错误码体系（`VAS-COMP-*` / `VAS-ASSET-*`）与行号定位。
2. 引入体素脚部防滑锁定（Foot-Lock / 接触相位约束）与视线追踪约束。
3. 落地 Native Voxel Generator 原语构建器，扩充至 30+ 标准体素资产与 20+ 动作 Clip。
4. 在不引入 AI 的确定性模式下完成完整 30 秒 **《红门》（The Red Door）** 基准样片与黄金回归基线。
