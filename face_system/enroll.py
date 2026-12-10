#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
enroll.py —— 人脸注册（录入）

流程（对应开题报告三级级联的前半 + 5 点对齐）：
  抓帧 -> RetinaFace 检测(框+5点) -> 相似变换对齐到112x112 -> MobileFaceNet 提特征
  -> 多帧平均 -> 写入本地人脸库 face_db.npz

依赖：align.py(检测+对齐) / recognizer.py(提特征) / face_db.py(库)
不依赖 OpenCV，仅 NumPy + Pillow + NCNN。
"""
import argparse
import os
import sys
import io
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import align
import liveness
import recognizer
import face_db
from recognition_pipeline import DEFAULT_LIVE_THRESHOLD

DB_PATH = os.path.join(HERE, "face_db.npz")


def enroll(name, num_frames=5, live_threshold=DEFAULT_LIVE_THRESHOLD):
    """从相机采集 num_frames 帧，对齐后平均提特征，注册为 name。"""
    if not name:
        print("ERROR: 必须提供姓名")
        return False

    anti_spoof = liveness.MiniFASNet()
    rec = recognizer.Recognizer()
    db = face_db.FaceDB(path=DB_PATH)
    if os.path.exists(DB_PATH):
        db.load(DB_PATH)

    embs = []
    for i in range(num_frames):
        try:
            data = align.grab_jpeg()
        except RuntimeError as e:
            print("相机错误（跳过）: %s" % e)
            continue
        dets = align.detect_faces_from_jpeg(data)
        f = align.largest_face(dets)
        if f is None:
            print("帧 %d: 未检测到人脸，跳过" % (i + 1))
            continue
        img = Image.open(io.BytesIO(data)).convert("RGB")
        live_scores = anti_spoof.predict(img, f[0])
        live_score = float(live_scores[liveness.MiniFASNet.REAL_CLASS])
        if live_score < live_threshold:
            print("帧 %d: 活体未通过，真人分数 %.4f，本帧不录入" %
                  (i + 1, live_score))
            continue
        aligned = align.warp_to_112(img, f[1])          # 5 点对齐 -> 112x112
        emb = rec.extract(aligned)
        embs.append(emb)
        print("帧 %d: 活体通过 %.4f，对齐提取完成，模长 %.4f" %
              (i + 1, live_score, float(np.linalg.norm(emb))))

    if not embs:
        print("ERROR: 没有成功采集到任何人脸，未注册。")
        return False

    avg = np.mean(embs, axis=0).astype(np.float32)
    avg = face_db.FaceDB.l2_normalize(avg)
    db.enroll(name, avg)
    db.save(DB_PATH)
    print("已注册 [%s]，当前库共 %d 人，代表向量模长 %.4f"
          % (name, len(db), float(np.linalg.norm(avg))))
    return True


def enroll_from_jpeg(data, name, num_frames=1,
                     live_threshold=DEFAULT_LIVE_THRESHOLD):
    """无相机的离线录入（用于测试）：直接对给定 JPEG 字节注册。"""
    anti_spoof = liveness.MiniFASNet()
    rec = recognizer.Recognizer()
    db = face_db.FaceDB(path=DB_PATH)
    if os.path.exists(DB_PATH):
        db.load(DB_PATH)
    dets = align.detect_faces_from_jpeg(data)
    f = align.largest_face(dets)
    if f is None:
        print("ERROR: 该图未检测到人脸")
        return False
    img = Image.open(io.BytesIO(data)).convert("RGB")
    live_scores = anti_spoof.predict(img, f[0])
    live_score = float(live_scores[liveness.MiniFASNet.REAL_CLASS])
    if live_score < live_threshold:
        print("ERROR: 活体未通过，真人分数 %.4f，未注册" % live_score)
        return False
    aligned = align.warp_to_112(img, f[1])
    emb = rec.extract(aligned)
    db.enroll(name, emb)
    db.save(DB_PATH)
    print("已注册 [%s]（离线，活体分数 %.4f），当前库共 %d 人" %
          (name, live_score, len(db)))
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="使用摄像头注册人脸")
    parser.add_argument("name", help="登记姓名")
    parser.add_argument("frames", nargs="?", type=int, default=5,
                        help="采集帧数，默认 5")
    parser.add_argument("--live-threshold", type=float, default=DEFAULT_LIVE_THRESHOLD,
                        help="活体判断阈值，默认 0.7")
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("采集帧数必须大于 0")
    if not 0.0 <= args.live_threshold <= 1.0:
        parser.error("活体判断阈值必须在 0 到 1 之间")
    enroll(args.name, args.frames, args.live_threshold)

