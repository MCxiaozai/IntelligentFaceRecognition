#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""共享的单图人脸活体判断与身份识别流程。"""

import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import align
import face_db
import liveness
import recognizer


HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(HERE, "face_db.npz")
DEFAULT_LIVE_THRESHOLD = 0.7
DEFAULT_IDENTITY_THRESHOLD = 0.4


class RecognitionPipeline:
    """复用模型实例，对单张 RGB 图像执行检测、活体判断和身份比对。"""

    def __init__(self, db_path=DEFAULT_DB_PATH,
                 live_threshold=DEFAULT_LIVE_THRESHOLD,
                 identity_threshold=DEFAULT_IDENTITY_THRESHOLD,
                 load_database=True):
        if not 0.0 <= live_threshold <= 1.0:
            raise ValueError("活体阈值必须在 0 到 1 之间")
        if not -1.0 <= identity_threshold <= 1.0:
            raise ValueError("身份相似度阈值必须在 -1 到 1 之间")

        self.live_threshold = float(live_threshold)
        self.identity_threshold = float(identity_threshold)
        self.liveness_model = liveness.MiniFASNet()
        self.recognizer = recognizer.Recognizer()
        self.database = face_db.FaceDB(path=db_path)
        if load_database:
            self.database.load(db_path)

    def extract_enrollment_embedding(self, image):
        """从单张图像提取注册特征；活体未通过时不返回特征。"""
        image = image.convert("RGB")
        detections = align.detect_faces_from_image(image)
        face = align.largest_face(detections)
        if face is None:
            return {"status": "未检测到人脸", "face_count": 0}, None

        box, landmarks = face
        scores = self.liveness_model.predict(image, box)
        live_score = float(scores[liveness.MiniFASNet.REAL_CLASS])
        info = {
            "status": "活体通过" if live_score >= self.live_threshold else "活体未通过",
            "face_count": len(detections),
            "detection_score": float(box[4]),
            "live_score": live_score,
        }
        if live_score < self.live_threshold:
            return info, None

        aligned = align.warp_to_112(image, landmarks)
        return info, self.recognizer.extract(aligned)

    def process_image(self, image):
        """处理单张图像，返回标注图和逐人脸结果。"""
        image = image.convert("RGB")
        annotated = image.copy()
        draw = ImageDraw.Draw(annotated)
        detections = align.detect_faces_from_image(image)
        results = []

        for box, landmarks in detections:
            live_scores = self.liveness_model.predict(image, box)
            live_score = float(live_scores[liveness.MiniFASNet.REAL_CLASS])
            item = {
                "box": [float(value) for value in box[:4]],
                "detection_score": float(box[4]),
                "live_score": live_score,
                "live_pass": live_score >= self.live_threshold,
                "identity": "未识别",
                "identity_score": None,
            }

            if live_score >= self.live_threshold:
                aligned = align.warp_to_112(image, landmarks)
                embedding = self.recognizer.extract(aligned)
                name, similarity = self.database.recognize(
                    embedding, threshold=self.identity_threshold)
                item["identity"] = name
                item["identity_score"] = float(similarity)
                label = "%s %.2f" % (name, similarity)
                color = (255, 0, 0) if name == "unknown" else (0, 160, 0)
            else:
                label = "SPOOF %.2f" % live_score
                color = (255, 0, 0)

            _draw_box(draw, item["box"], label, color)
            results.append(item)

        return annotated, results

    def enroll_embedding(self, name, embedding):
        """把一个人的特征写入内存中的本地人脸库。"""
        if not name.strip():
            raise ValueError("姓名不能为空")
        self.database.enroll(name.strip(), embedding)

    def save_database(self, path=None):
        """保存当前人脸库。"""
        self.database.save(path)


def _draw_box(draw, box, label, color):
    """在人脸框上绘制结果文字。"""
    x1, y1, x2, y2 = box
    draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
    try:
        font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        font = ImageFont.truetype(font_path, 16)
    except Exception:
        font = ImageFont.load_default()
    draw.text((x1, max(0, y1 - 18)), label, fill=color, font=font)

