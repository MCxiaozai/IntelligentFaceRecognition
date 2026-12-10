#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
recognize_stream.py —— 实时人脸识别（鉴权）

流程（对应开题报告「实时鉴权」）：
  抓帧 -> RetinaFace(框+5点) -> 5点对齐 -> 提特征 -> 与本地人脸库比对
  -> 在检测框上绘制“姓名+分数” -> 保存 recognize_out.jpg

依赖：align.py(检测+对齐) / recognizer.py(提特征) / face_db.py(库)
不依赖 OpenCV，仅 NumPy + Pillow + NCNN。

用法:
  python3 recognize_stream.py          # 无限运行，Ctrl+C 退出
  python3 recognize_stream.py 10       # 运行 10 秒后自动退出
"""
import argparse
import os
import sys
import io
import time
import select
import subprocess
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from recognition_pipeline import (
    DEFAULT_DB_PATH,
    DEFAULT_IDENTITY_THRESHOLD,
    DEFAULT_LIVE_THRESHOLD,
    RecognitionPipeline,
)

OUT_PATH = os.path.join(HERE, "recognize_out.jpg")


class CameraStream:
    """持续读取摄像头输出，避免每帧重新启动采集进程。"""

    def __init__(self, device="/dev/video0", width=640, height=360):
        self.device = device
        self.width = width
        self.height = height
        self.buffer = bytearray()
        self.process = None
        self._start()

    def _start(self):
        """启动持续输出 JPEG 帧的摄像头进程。"""
        command = [
            "v4l2-ctl", "-d", self.device,
            "--set-fmt-video=width=%d,height=%d,pixelformat=MJPG" %
            (self.width, self.height),
            "--stream-mmap", "--stream-count=0", "--stream-to=-",
        ]
        self.process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            bufsize=0)

    def _restart(self):
        """关闭异常采集进程并重新启动。"""
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.buffer.clear()
        self._start()

    def read_frame(self):
        """从字节流中取出一帧完整 JPEG；采集超时或中断时自动重启。"""
        while True:
            if self.process.poll() is not None:
                self._restart()
                continue

            ready, _, _ = select.select([self.process.stdout], [], [], 2.0)
            if not ready:
                self._restart()
                continue

            chunk = self.process.stdout.read(4096)
            if not chunk:
                self._restart()
                continue
            self.buffer.extend(chunk)

            if len(self.buffer) > 2 * 1024 * 1024:
                self.buffer.clear()
                continue

            start = self.buffer.find(b"\xff\xd8")
            if start < 0:
                if len(self.buffer) > 1:
                    del self.buffer[:-1]
                continue
            if start > 0:
                del self.buffer[:start]

            end = self.buffer.find(b"\xff\xd9", 2)
            if end >= 0:
                frame = bytes(self.buffer[:end + 2])
                del self.buffer[:end + 2]
                return frame

    def close(self):
        """结束持续采集进程。"""
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


def main(duration=0.0, db_path=DEFAULT_DB_PATH,
         live_threshold=DEFAULT_LIVE_THRESHOLD,
         identity_threshold=DEFAULT_IDENTITY_THRESHOLD):
    pipeline = RecognitionPipeline(
        db_path=db_path,
        live_threshold=live_threshold,
        identity_threshold=identity_threshold,
    )
    print("人脸库人数: %d，活体阈值: %.2f，识别阈值: %.2f" %
          (len(pipeline.database), live_threshold, identity_threshold))
    if len(pipeline.database) == 0:
        print("（提示：库为空，所有结果都会是 unknown；先跑 enroll.py 注册）")

    start = time.time()
    frame = 0
    camera = CameraStream()
    try:
        while True:
            if duration > 0 and (time.time() - start) > duration:
                break
            data = camera.read_frame()

            img = Image.open(io.BytesIO(data)).convert("RGB")
            annotated, results = pipeline.process_image(img)

            if not results:
                print("[帧 %d] 未检测到人脸" % frame)
            for result in results:
                live_score = result["live_score"]
                if not result["live_pass"]:
                    print("[帧 %d] 活体未通过，拦截身份识别，真人分数 %.4f" %
                          (frame, live_score))
                    continue

                name = result["identity"]
                score = result["identity_score"]
                print("[帧 %d] 活体通过 %.4f，识别: %s，分数 %.4f" %
                      (frame, live_score, name, score))

            annotated.save(OUT_PATH)
            frame += 1
            time.sleep(0.05)    # 轻微节流，降低 CPU 占用
    except KeyboardInterrupt:
        print("\n用户中断，退出。")
    finally:
        camera.close()
    print("识别结束，共处理 %d 帧，最后结果存于 %s" % (frame, OUT_PATH))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="运行树莓派摄像头实时人脸识别")
    parser.add_argument("duration", nargs="?", type=float, default=0.0,
                        help="运行时长（秒）；省略时持续运行")
    parser.add_argument("--db", default=DEFAULT_DB_PATH,
                        help="本地人脸库文件路径")
    parser.add_argument("--live-threshold", type=float, default=DEFAULT_LIVE_THRESHOLD,
                        help="活体判断阈值，默认 0.7")
    parser.add_argument("--identity-threshold", type=float, default=DEFAULT_IDENTITY_THRESHOLD,
                        help="身份相似度阈值，默认 0.4")
    args = parser.parse_args()
    main(args.duration, args.db, args.live_threshold, args.identity_threshold)

