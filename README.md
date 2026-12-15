# wiggle-dog-overlay

将抖音爆款**「看见小狗的样子烦恼就走了」**手绘开心摇摆小狗动画，根据画面内容动态决定落位与数量（默认放 1 只，仅双主体或开阔大场景放 2~3 只，不套固定坐标）精准叠加到任意用户上传的**图片或视频**上，本地离线直出单个高清 H.264 MP4 的 Agent Skill。

## 效果特点
- **OpenCV 视觉加速 + 零装包离线运行**：在预装 OpenCV 的端内沙箱中原生启用 C++ 锐边缩放/模糊、CIE Lab 显著性、Haar 人脸/猫脸 + HOG 人物保护、Canny+HoughLinesP 结构水平支撑线检测与视频帧间运动避让；无 OpenCV 环境自动无缝降级纯 `Pillow` + `NumPy`，100% 离线零外链。
- **默认清爽 1 只，位置与大小全动态适配**：不设固定默认位置，也不套统一死板尺寸——内置 OpenCV 距离变换按局部无遮挡口袋大小在 `0.55~1.45` 之间自动动态缩放（紧凑空隙/小落点自动缩小精致，开阔天空/大留白自动放大有主角感）；支持 Agent 看图通过 `--dogs` / `--dog` 传参，默认优先 1 只，仅双主体或极开阔场景叠加 2~3 只。
- **1.00s 丝滑无缝循环**：内置经 14 周期时域平均降噪与解析抠像提取的 30 帧（30fps）亚像素透明通道摇摆小狗序列（垂耳弹跳、左右摇摆、尾巴来回晃动），无蓝边杂点残留。
- **图片 & 视频双输入支持**：
  - 图片输入：自动校正 EXIF 旋转，默认输出 15.23s 原声同款成片（含 0.27s 开场踩点定格）。
  - 视频输入：自动校正手机旋转元数据，保持原视频帧率与时长，任意时长无缝循环摇摆。
- **逐只独立显色 & 4 种音轨模式**：每只小狗独立采样可见区域中位数亮度，常规/暗色/蓝天背景输出纯白线条、极亮阴天/白墙自动切深炭灰（`--color auto`）或补柔和暗影（`--shadow auto`）；支持 `reference` / `original` / `mix` / `mute`。
- **纯粹单文件输出**：只输出最终 1 个 `.mp4` 文件，不生成质检序列帧、封面图或报告文件。

## 目录结构
- [`SKILL.md`](./SKILL.md) — Agent 完整执行说明、看图选位规则与参数规范
- [`scripts/render.py`](./scripts/render.py) — 纯离线内容感知选位与图片/视频叠加渲染脚本
- [`assets/dog_alpha.npz`](./assets/dog_alpha.npz) — 30 帧无损亚像素透明通道无缝循环序列
- [`assets/reference.m4a`](./assets/reference.m4a) — 15.21s 原声 AAC 配乐
- [`assets/meta.json`](./assets/meta.json) — 参考比例与循环节拍元数据
- [`requirements.txt`](./requirements.txt) — Python 依赖（`numpy`、`pillow`，可选 `opencv-python-headless` 加速）

## 快速运行
```bash
# 1. 自动根据画面内容决定落位与数量（默认 1 只，极开阔才 2~3 只），只输出 1 个 MP4
python3 scripts/render.py --input photo.jpg --out out/result.mp4

# 2. 按画面内容指定 2 只小狗（JSON 方式，支持每只独立 scale / anchor / flip / offset）
python3 scripts/render.py --input portrait.jpg --out out/portrait_dogs.mp4 \
  --dogs '[{"x": 0.82, "y": 0.63, "scale": 0.84, "anchor": "bottom-center"}, {"x": 0.265, "y": 0.568, "scale": 0.68, "anchor": "bottom-center", "flip": true}]'

# 3. 叠加到用户视频（保持原视频帧率与时长，保留原声并混入配乐）
python3 scripts/render.py --input clip.mp4 --out out/clip_dogs.mp4 --audio mix --bgm-volume 0.75
```
仅输出单个高清 MP4 文件（H.264 `yuv420p` + AAC）。
