# FelixSoccer

足球录像离线复盘原型。将固定机位录像中的人体检测结果投影至二维战术板，生成同步回放、分段跑位轨迹和活动热区。当前仅经过模拟流程测试，尚未在真实比赛上评估。

当前适用固定机位、恒定帧率、已校正畸变的单段录像。机位移动、变焦或切镜会导致坐标失效。先截取固定镜头片段。请用实际尺寸修改 pitch.json，默认 105 × 68 米仅为示例。ground 可以替换为至少四个分布广、无三点共线的可见标志点的米制坐标。

安装时运行 `python3 -m venv .venv` 和 .venv/bin/pip install -r requirements.txt，将 [YOLO11n 权重](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) 放到 models/ 下。

```sh
mkdir -p runs models
.venv/bin/python calibrate.py input.mp4 pitch.json runs/field.json
.venv/bin/python match.py input.mp4 runs/field.json runs/game01
.venv/bin/python smoke.py
```

先创建 runs 目录。标定按 ground 顺序点首帧，默认左上、右上、右下、左下。U 撤销，回车写入新文件。分析输出目录需为新路径。复用检测可加 --boxes runs/game01/boxes.jsonl，仅限相同原片。

- review.mp4 是无声并排复盘。黄色为新片段或歧义，蓝色表示连续匹配。灰圈显示最近 5 秒内丢失的位置，数字为距上次看见的秒数。last_seen.json 永久保存各片段最后的 [秒,x米,y米]。
- observations.csv 中 T 编号仅指连续轨迹，person_score 是人体检测置信度。相邻帧按场地距离双向唯一时续接，仍可能误接。多个候选冲突时 ambiguous 不分配编号，丢失 lost 不写坐标。重新出现从新编号开始。没有自动分队、号码识别或裁判过滤。
- 持续至少一秒的片段导出 path 和 heat 图片。热区按观测时长累积后逐图归一化，颜色深浅不能直接跨图比较。图上场线为示意。
- smoke.py 使用合成视频与预设检测框验证处理逻辑，不衡量真人检测精度。长视频尚未压测。

## 许可

[AGPL-3.0](../LICENSE)。仓库不包含模型权重或比赛录像。
