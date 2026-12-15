# wiggle-dog-overlay

将抖音爆款**「看见小狗的样子烦恼就走了」**白色手绘开心摇摆小狗动画精准叠加到任意用户上传的**图片或视频**上，本地离线直出高清 H.264 MP4 的 Agent Skill。

## 效果特点
- **1.00s 丝滑无缝循环**：内置经 14 周期时域平均降噪与解析抠像提取的 30 帧（30fps）亚像素透明通道摇摆小狗序列（垂耳弹跳、左右摇摆、尾巴来回晃动），无蓝边杂点残留。
- **图片 & 视频双输入支持**：
  - 图片输入：自动校正 EXIF 旋转，默认输出 15.23s 原声同款成片（含 0.27s 开场踩点定格）。
  - 视频输入：自动校正手机旋转元数据，保持原视频帧率与时长，任意时长无缝循环摇摆。
- **智能清晰度与 4 种音轨模式**：默认复刻原片中上方天空居中构图（`x=0.50, y=0.35`），支持亮背景自动补柔和暗影（`--shadow auto`）、高清放大锐边还原、自定义位置/缩放/颜色，以及 `reference`（原版 BGM）/ `original`（原视频原声）/ `mix`（混音）/ `mute`（静音）。

## 目录结构
- [`SKILL.md`](./SKILL.md) — Agent 完整执行说明与参数规范
- [`scripts/render.py`](./scripts/render.py) — 纯本地离线图片/视频叠加与质检脚本
- [`assets/dog_alpha.npz`](./assets/dog_alpha.npz) — 30 帧无损亚像素透明通道无缝循环序列
- [`assets/reference.m4a`](./assets/reference.m4a) — 15.21s 原声 AAC 配乐
- [`assets/meta.json`](./assets/meta.json) — 参考比例与循环节拍元数据
- [`requirements.txt`](./requirements.txt) — Python 依赖

## 快速运行
```bash
pip install -r requirements.txt

# 1. 风景/人像照一键复刻抖音原片同款（中上方居中 + 15.23s 原声节拍同步）
python scripts/render.py --input seaside.jpg --out out/dog_photo

# 2. 叠加到用户视频（保持原视频帧率与时长，保留原声或混音）
python scripts/render.py --input clip.mp4 --out out/dog_video --audio mix --bgm-volume 0.75
```
输出 `output.mp4`（H.264 `yuv420p` + AAC）、`qa_keyframes.jpg`（6 帧质检接触表）与 `cover.png`。
