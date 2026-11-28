# 胖橘老大 (Boss Cat) — 宫崎骏吉卜力风格 2D 骨骼角色母版与动画管线

本目录为“退隐江湖胖橘老大”建立了一套**固定角色、可长期连载复用**的 2D 骨骼切件资产与自动动画生成管线（兼容 **Moho Pro 13**）。

## 1. 目录结构

- `output/boss_cat_ghibli_demo.mp4`：渲染完成的 **1080p / 24fps / 12秒** 宫崎骏风格四幕性格演示短片（含音效与字幕）。
- `moho_plugin/Build_BossCat_Rig/Build_BossCat_Rig.lua`：**Moho 13 一键组装菜单脚本**，在 Moho 13 中运行即可自动生成完整骨骼树（11 根骨骼，含独立双耳与 3 节柔性尾巴）、6 状态表情/口型切换层（`SwitchLayer`），并自动保存：
  - `boss_cat_master_rig.moho`（第 0 帧干净角色母版，供后续第 2～100 集直接调用）
  - `boss_cat_demo_ep01.moho`（完整 288 帧四幕动画工程）
- `assets/parts/`：已完成去底精修与头骨像素对齐的标准部件库（PNG 透明通道）：
  - **身体骨骼部件**：`torso.png`（壮硕虎斑躯干）、`arm_R.png`（亮爪挥拍右臂）、`arm_L.png`（左臂）、`leg_R.png` / `leg_L.png`（短粗后腿）、`ear_R.png` / `ear_L.png`（独立可压平飞机耳）、`tail.png`（三节样条弯曲虎斑尾）
  - **6 状态对齐表情与口型头（`460×460` 统一头骨锚点，左眼下固定旧伤疤）**：
    - `face_glare.png`（默认半眯眼大佬嫌弃脸）
    - `face_blink.png`（自然闭眼眨眼）
    - `face_talk.png`（快语速吐槽/吹牛张嘴）
    - `face_roar.png`（暴躁炸毛露尖牙怒吼）
    - `face_shock.png`（突发状况瞳孔地震）
    - `face_food_love.png`（见美食秒怂星星眼流口水 `:3`）
  - **道具与吉卜力水彩场景**：`grilled_fish.png`（竹签盐烤鱼）、`ghibli_veranda_bg.png`（午后日式木廊庭院背景）
- `scripts/`：
  - `slice_and_clean_parts.py`：外轮廓连通域抠图、边缘去白边与 6 表情头骨对齐脚本
  - `render_ghibli_short.py`：骨骼层级运动学、3 节尾巴样条网格变形、躯干炸毛挤压拉伸、运镜震屏与音视频合成脚本

## 2. 如何在 Moho 13 中打开并编辑骨骼工程

1. 打开 `C:\Program Files\Smith Micro\Moho 13\Moho.exe`。
2. 点击顶部菜单 **`Scripts` -> `Install Script...`**，选择目录 `e:\Codes\mincrav\moho_boss_cat\moho_plugin`（或将 `Build_BossCat_Rig.lua` 复制到你的 Moho 自定义内容目录 `Scripts/Menu/` 下）。
3. 点击顶部菜单 **`Scripts` -> `生成胖橘老大角色母版与演示动画 (Boss Cat)`**，即可一键在当前窗口生成完整骨骼树与表情切换层，并自动在项目根目录保存 `boss_cat_master_rig.moho` 与 `boss_cat_demo_ep01.moho`。

## 3. 后续长期连载怎么更新下一集？

角色母版与表情库已经完全固定：后续制作新剧集只需写出分镜台词（需要新场景或新道具时补充单张 PNG），直接复用 `assets/parts/` 与 `boss_cat_master_rig.moho` 编排关键帧并渲染即可，角色外观与伤疤细节将保持 **100% 跨集一致**。
