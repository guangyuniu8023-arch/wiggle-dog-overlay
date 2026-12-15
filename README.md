# wiggle-dog-overlay

将抖音爆款**「看见小狗的样子烦恼就走了」**手绘开心摇摆小狗动画，根据画面内容动态决定位置与数量（1~3 只，不套固定坐标）精准叠加到任意用户上传的**图片或视频**上，本地离线直出单个高清 H.264 MP4 的 Agent Skill。

## 效果特点
- **零重型依赖，端内沙箱开箱即跑**：仅依赖 Python 3.10+、`Pillow`、`NumPy` 与 `ffmpeg`，无需 `opencv-python` 或运行时联网装包，100% 离线零外链。
- **内容驱动动态选位 & 1~3 只灵活叠加**：不设固定默认位置；支持 Agent 看图通过 `--dogs` / `--dog` 传入 1~3 只小狗的位置、大小、贴底落脚点（`bottom-center`）、镜像与相位，也支持脚本内置的内容感知自动选位（避开主体、优先留白与水平支撑面、按画面开阔度自动决定 1~3 只）。
- **1.00s 丝滑无缝循环**：内置经 14 周期时域平均降噪与解析抠像提取的 30 帧（30fps）亚像素透明通道摇摆小狗序列（垂耳弹跳、左右摇摆、尾巴来回晃动），无蓝边杂点残留。
- **图片 & 视频双输入支持**：
  - 图片输入：自动校正 EXIF 旋转，默认输出 15.23s 原声同款成片（含 0.27s 开场踩点定格）。
  - 视频输入：自动校正手机旋转元数据，保持原视频帧率与时长，任意时长无缝循环摇摆。
- **逐只独立显色 & 4 种音轨模式**：每只小狗独立采样可见区域中位数亮度，常规/暗色/蓝天背景输出纯白线条、极亮阴天/白墙自动切深炭灰（`--color auto`）或补柔和暗影（`--shadow auto`）；支持 `reference` / `original` / `mix` / `mute`。
- **纯粹单文件输出**：只输出最终 1 个 `.mp4` 文件，不生成质检序列帧、封面图或报告文件。

## 目录结构
- [`SKILL.md`](./SKILL.md) — Agent 完整执行说明、看图选位规则与参数规范
- [`scripts/render.py`](./scripts/render.py) — 纯离线图片/视频内容感知选位与叠加渲染脚本
- [`assets/dog_alpha.npz`](./assets/dog_alpha.npz) — 30 帧无损亚像素透明通道无缝循环序列
- [`assets/reference.m4a`](./assets/reference.m4a) — 15.21s 原声 AAC 配乐
- [`assets/meta.json`](./assets/meta.json) — 参考比例与循环节拍元数据
- [`requirements.txt`](./requirements.txt) — 轻量 Python 依赖（`numpy`、`pillow`）

## 快速运行
```bash
# 本地运行需 Python 3.10+、Pillow、NumPy 与 ffmpeg

# 1. 自动根据画面内容决定小狗数量（1~3 只）与落位，只输出 1 个 MP4
python3 scripts/render.py --input photo.jpg --out out/result.mp4

# 2. 按画面内容指定 2 只小狗（JSON 方式，支持每只独立 scale / anchor / flip / offset）
python3 scripts/render.py --input portrait.jpg --out out/portrait_dogs.mp4 \
  --dogs '[{"x": 0.22, "y": 0.34, "scale": 0.95}, {"x": 0.80, "y": 0.28, "scale": 0.72, "flip": true}]'

# 3. 叠加到用户视频（保持原视频帧率与时长，保留原声并混入配乐）
python3 scripts/render.py --input clip.mp4 --out out/clip_dogs.mp4 --audio mix --bgm-volume 0.75
```
仅输出单个高清 MP4 文件（H.264 `yuv420p` + AAC）。
