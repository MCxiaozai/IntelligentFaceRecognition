# 本地人脸识别与活体检测

本文说明 `face_system` 当前已有的代码和模型、运行条件、录入和识别方法，以及仍需完成的验证。代码和模型文件已纳入仓库，但仍需准备运行环境、人脸库并完成目标设备验证。

## 当前实现

实时识别按以下顺序处理每一帧：

```text
摄像头取帧
  → RetinaFace 检测人脸和五个关键点
  → MiniFASNetV2 判断活体
  → 活体通过后进行五点对齐
  → MobileFaceNet 提取并归一化特征
  → 与本地人脸库计算相似度
  → 返回已登记身份或“未识别”
```

未检测到人脸时返回未检测结果；活体未通过时拦截后续身份比对。主流程通过 NCNN 加载模型，不调用 OpenCV。实时摄像头入口是 `recognize_stream.py`，摄像头注册入口是 `enroll.py`。`offline_pipeline.py` 支持静态图像录入、批量识别和阈值扫描。人脸特征库由 `face_db.py` 管理，以本地 `.npz` 文件保存。

图像处理按模型输入要求执行：RetinaFace 使用彩色图像并进行通道转换和减均值；MiniFASNetV2 对检测框外扩裁剪并缩放到 80×80；MobileFaceNet 使用五点对齐后的 112×112 图像，模型图内含像素归一化；提取的人脸特征再做 L2 归一化。不要在模型前统一改为灰度图或随意均衡化，以免改变模型预期输入。

## 当前工作区状态

本说明对应的当前工作区检查结果：

- 识别、活体判断、特征提取和本地比对的调用代码已经接通。
- 摄像头注册、实时识别和静态图片处理入口已经提供。
- RetinaFace、MiniFASNetV2 和 MobileFaceNet 所需的 NCNN 参数文件与权重文件已包含在仓库的 `models` 目录中。
- `face_system` 目录下目前没有找到 `face_db.npz`，尚无已登记人员数据。
- 活体阈值默认 0.7，身份相似度阈值默认 0.4；二者尚未用项目摄像头样本完成校准。
- 项目组曾反馈树莓派端测试可以运行，但测试版本、覆盖步骤和性能数据没有记录，不能据此确认当前工作区的完整流程已验收。

因此，下载完整仓库后无需另外下载上述三个模型；但仍需在运行设备安装依赖、录入人员生成 `face_db.npz`，才能进行真实身份识别。以下命令说明操作方式。

## 运行前准备

在树莓派或兼容的 Linux 环境中准备 Python 版 NCNN、NumPy、Pillow，以及以下模型文件：

Python 包和系统工具是运行依赖，不是模型文件；它们不会因下载仓库而自动安装。当前仓库没有依赖清单或自动安装脚本。如果树莓派上已经安装，可以直接使用，无需重复下载；否则需要按树莓派的系统版本和处理器架构安装兼容版本。可先检查 Python 包是否可导入：

```bash
python3 -c "import ncnn, numpy, PIL; print('Python 依赖可用')"
```

摄像头注册和实时识别还需要 Linux 的 V4L2 摄像头支持及 `v4l2-ctl`（通常由 `v4l-utils` 软件包提供）；静态图片流程不需要访问摄像头。Python 标准库模块无需另外安装。

| 用途 | 文件路径 |
| --- | --- |
| 人脸检测与关键点 | `models/retinaface/face.param`、`models/retinaface/face.bin` |
| 活体检测 | `models/liveness/MiniFASNetV2.ncnn.param`、`models/liveness/MiniFASNetV2.ncnn.bin` |
| 人脸特征提取 | `models/facenet/mobilefacenet.param`、`models/facenet/mobilefacenet.bin` |

上述模型文件已放在仓库 `face_system/models/` 下对应目录中。下载时应保留这些文件。当前识别主流程使用 RetinaFace；`models/rfb640/` 中的 RFB-640 是备用检测模型，不参与上述主流程。摄像头还需能被 V4L2 访问，默认设备为 `/dev/video0`。

## 摄像头注册

进入树莓派上的程序目录，确保摄像头已连接，然后运行：

```bash
cd ~/face_system
python3 enroll.py "张三" 5
```

程序尝试采集 5 帧，对每帧进行人脸检测和活体判断。通过活体判断的帧才会用于提取特征；采集结束后，将该人员的代表特征保存到 `face_system/face_db.npz`。姓名应使用稳定、唯一的登记名称。同一姓名再次注册会更新已有代表特征。

活体阈值可通过参数调整，例如：

```bash
python3 enroll.py "张三" 5 --live-threshold 0.7
```

阈值 0.7 是当前起始值，不代表已经校准。录入失败时，先检查模型文件、摄像头画面和终端报错；若真人帧未通过，不要把它记作已成功录入。

## 摄像头实时识别

人员录入后运行：

```bash
python3 recognize_stream.py 30
```

程序运行 30 秒；省略时长则持续运行，按 `Ctrl+C` 退出。终端会显示每帧的人脸、活体和身份结果，最后一帧标注图保存为 `recognize_out.jpg`。如需使用指定的人脸库或调整阈值：

```bash
python3 recognize_stream.py 30 --db face_db.npz --live-threshold 0.7 --identity-threshold 0.4
```

实时入口默认读取 `face_system/face_db.npz`。库为空时，身份结果会是未识别。

## 静态图像录入与批量识别

没有摄像头时，可用静态图像检查离线处理流程。将待录入图片按姓名分目录，目录和输出文件都放在项目内：

```text
face_system/samples/
├── enroll/
│   ├── 张三/
│   │   ├── 正脸.jpg
│   │   └── 侧脸.jpg
│   └── 李四/
│       └── 正脸.jpg
└── recognize/
    └── 待识别图片.jpg
```

首次生成人脸库：

```bash
cd ~/face_system
python3 offline_pipeline.py enroll --input-root samples/enroll --db samples/face_db.npz
```

之后新增或更新人员时，在命令末尾增加 `--append`，否则会按本次图片重新生成该人脸库：

```bash
python3 offline_pipeline.py enroll --input-root samples/enroll --db samples/face_db.npz --append
```

批量识别并保存结果：

```bash
python3 offline_pipeline.py recognize --input samples/recognize --db samples/face_db.npz --output-dir samples/results
```

识别命令也可把 `--input` 指向单张图片。目录默认只读取当前层；需要遍历子目录时增加 `--recursive`。输出目录包含标注后的图像和 `results.csv`；表中记录检测分数、活体分数、活体结果、身份结果、相似度和处理错误。

静态图片录入仍要通过活体判断。网上下载的人脸照片可用于检查检测和处理链路，但不能替代摄像头拍摄的真人、打印攻击和屏幕回放样本，也不能用来验收活体防伪效果。

## 活体阈值评估

准备带标签的 CSV，列名为 `path,label`。`path` 是相对于识别输入目录的图片路径，`label` 使用 `real` 或 `attack`：

```csv
path,label
真人/样本1.jpg,real
打印攻击/样本1.jpg,attack
屏幕回放/样本1.jpg,attack
```

运行识别时增加标签文件：

```bash
python3 offline_pipeline.py recognize --input samples/evaluation --db samples/face_db.npz --output-dir samples/evaluation_results --labels samples/labels.csv
```

程序会生成 `threshold_sweep.csv`，列出不同活体阈值下的攻击通过率和真人拒绝率。扫描只统计恰好检测到一张人脸的已标注图片；多脸或未检测到人脸的样本会被排除。评估结果只代表这批样本，正式阈值仍需用项目摄像头和明确记录的样本集确定。

## 尚需完成

1. 在目标环境安装 NCNN、NumPy、Pillow，并确认仓库内的三个模型能正常加载。
2. 在本地或树莓派录入人员，生成并备份 `face_db.npz`；没有该文件时不能验证已登记身份识别。
3. 在当前代码版本运行单张图像和批量图像流程，检查模型输入输出、识别结果及错误处理。
4. 设备可用后，验证摄像头取帧到活体拦截、特征提取和身份返回的完整链路。
5. 用真人、打印照片和屏幕回放样本评估活体阈值；用已登记人与未登记人员样本评估身份阈值。当前活体判断是单帧判断，尚未实现多帧融合。
6. 在树莓派记录帧率、各阶段耗时、内存和长时间运行情况；开题报告提出的断网运行、1–10 人登记和连续运行等项目仍需按实际条件验证。

在上述验证完成前，不应把默认阈值写成准确率或防伪效果结论，也不应把代码接通等同于目标设备验收完成。

warning: in the working copy of 'face_system/README.md', LF will be replaced by CRLF the next time Git touches it
