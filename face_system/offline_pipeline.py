#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""使用静态图像离线运行注册、活体判断和身份识别流程。"""

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from recognition_pipeline import (
    DEFAULT_IDENTITY_THRESHOLD,
    DEFAULT_LIVE_THRESHOLD,
    RecognitionPipeline,
)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(source, recursive=False):
    """收集单张图像或目录中的图像文件。"""
    source = Path(source).expanduser().resolve()
    if source.is_file():
        if source.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError("不支持的图像格式：%s" % source.suffix)
        return [source], source.parent
    if not source.is_dir():
        raise FileNotFoundError("输入路径不存在：%s" % source)

    iterator = source.rglob("*") if recursive else source.iterdir()
    images = sorted(path for path in iterator
                    if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError("输入目录中没有支持的图像文件：%s" % source)
    return images, source


def relative_name(path, root):
    """生成稳定、适合写入结果表的相对路径。"""
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


def load_liveness_labels(csv_path):
    """读取 path,label 格式的活体标签表。"""
    labels = {}
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"path", "label"}.issubset(reader.fieldnames):
            raise ValueError("标签表必须包含 path 和 label 两列")
        for row in reader:
            key = Path(row["path"].strip()).as_posix()
            value = row["label"].strip().lower()
            if value in {"real", "live", "真人", "真实"}:
                label = "real"
            elif value in {"attack", "spoof", "fake", "攻击", "伪造"}:
                label = "attack"
            else:
                raise ValueError("无法识别标签 %r（文件：%s）" % (row["label"], key))
            labels[key] = label
    return labels


def save_threshold_sweep(samples, output_path):
    """根据带标签的单人脸样本输出阈值扫描结果，不自动更改默认阈值。"""
    real_scores = [score for label, score in samples if label == "real"]
    attack_scores = [score for label, score in samples if label == "attack"]
    if not real_scores or not attack_scores:
        print("阈值扫描未生成：标签表需要同时包含真人和攻击样本。")
        return

    with open(output_path, "w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["活体阈值", "攻击通过率", "真人拒绝率", "真人通过率"])
        for step in range(101):
            threshold = step / 100.0
            apcer = sum(score >= threshold for score in attack_scores) / len(attack_scores)
            bpcer = sum(score < threshold for score in real_scores) / len(real_scores)
            writer.writerow(["%.2f" % threshold, "%.6f" % apcer,
                             "%.6f" % bpcer, "%.6f" % (1.0 - bpcer)])
    print("阈值扫描已写入：%s" % output_path)


def run_enroll(args):
    """按“根目录/姓名/图像文件”结构离线生成人脸库。"""
    source = Path(args.input_root).expanduser().resolve()
    if not source.is_dir():
        raise NotADirectoryError("注册输入必须是目录：%s" % source)

    people = sorted(path for path in source.iterdir() if path.is_dir())
    if not people:
        raise ValueError("注册目录下应按姓名建立子目录")

    pipeline = RecognitionPipeline(
        db_path=args.db,
        live_threshold=args.live_threshold,
        load_database=args.append,
    )
    enrolled_count = 0
    for person in people:
        images = sorted(path for path in person.rglob("*")
                        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
        embeddings = []
        for path in images:
            try:
                with Image.open(path) as image:
                    result, embedding = pipeline.extract_enrollment_embedding(image)
                if embedding is None:
                    print("跳过 %s：%s" % (path, result["status"]))
                    continue
                embeddings.append(embedding)
                print("通过 %s：真人分数 %.4f" % (path, result["live_score"]))
            except Exception as exc:
                print("处理失败 %s：%s" % (path, exc))

        if not embeddings:
            print("未录入 %s：没有通过检测和活体判断的图像" % person.name)
            continue
        average = np.mean(np.stack(embeddings), axis=0).astype(np.float32)
        pipeline.enroll_embedding(person.name, average)
        enrolled_count += 1
        print("已汇总 %s 的 %d 张有效图像" % (person.name, len(embeddings)))

    if enrolled_count == 0:
        raise RuntimeError("没有任何人员成功录入；未保存人脸库")
    Path(args.db).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
    pipeline.save_database(args.db)
    print("人脸库已保存：%s（本次录入 %d 人）" % (args.db, enrolled_count))


def run_recognize(args):
    """批量处理静态图像，保存标注结果、分数表和可选阈值扫描表。"""
    images, root = collect_images(args.input, recursive=args.recursive)
    database_path = Path(args.db).expanduser().resolve()
    if not database_path.is_file():
        raise FileNotFoundError("人脸库文件不存在：%s" % database_path)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = load_liveness_labels(args.labels) if args.labels else {}
    pipeline = RecognitionPipeline(
        db_path=args.db,
        live_threshold=args.live_threshold,
        identity_threshold=args.identity_threshold,
    )

    results_path = output_dir / "results.csv"
    sweep_samples = []
    with open(results_path, "w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "图像", "检测人脸数", "人脸序号", "检测分数", "真人分数",
            "活体结果", "身份结果", "相似度", "错误信息",
        ])
        writer.writeheader()

        for path in images:
            image_name = relative_name(path, root)
            try:
                with Image.open(path) as source_image:
                    annotated, faces = pipeline.process_image(source_image)
                output_path = output_dir / Path(image_name)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                if output_path.suffix.lower() in {".jpg", ".jpeg"}:
                    annotated.save(output_path, quality=92)
                else:
                    annotated.save(output_path)

                if not faces:
                    writer.writerow({"图像": image_name, "检测人脸数": 0,
                                     "人脸序号": "", "检测分数": "",
                                     "真人分数": "", "活体结果": "未检测到人脸",
                                     "身份结果": "", "相似度": "", "错误信息": ""})
                    print("未检测到人脸：%s" % image_name)
                    continue

                for index, face in enumerate(faces, start=1):
                    writer.writerow({
                        "图像": image_name,
                        "检测人脸数": len(faces),
                        "人脸序号": index,
                        "检测分数": "%.6f" % face["detection_score"],
                        "真人分数": "%.6f" % face["live_score"],
                        "活体结果": "通过" if face["live_pass"] else "拦截",
                        "身份结果": face["identity"],
                        "相似度": ("%.6f" % face["identity_score"]
                                   if face["identity_score"] is not None else ""),
                        "错误信息": "",
                    })
                if image_name in labels and len(faces) == 1:
                    sweep_samples.append((labels[image_name], faces[0]["live_score"]))
                elif image_name in labels:
                    print("阈值扫描忽略多脸图像：%s" % image_name)
                print("已处理 %s：检测到 %d 张脸" % (image_name, len(faces)))
            except Exception as exc:
                writer.writerow({"图像": image_name, "检测人脸数": "",
                                 "人脸序号": "", "检测分数": "",
                                 "真人分数": "", "活体结果": "处理失败",
                                 "身份结果": "", "相似度": "",
                                 "错误信息": str(exc)})
                print("处理失败 %s：%s" % (image_name, exc))

    if args.labels:
        save_threshold_sweep(sweep_samples, output_dir / "threshold_sweep.csv")
    print("识别结果：%s" % results_path)
    print("标注图像目录：%s" % output_dir)


def build_parser():
    parser = argparse.ArgumentParser(
        description="离线处理人脸图像，不访问摄像头；结果仅用于开发阶段检查。")
    commands = parser.add_subparsers(dest="command", required=True)

    enroll = commands.add_parser(
        "enroll", help="从按姓名分目录的图像中生成人脸库")
    enroll.add_argument("--input-root", required=True,
                        help="注册图像根目录，子目录名作为姓名")
    enroll.add_argument("--db", required=True, help="输出的人脸库文件路径")
    enroll.add_argument("--live-threshold", type=float, default=DEFAULT_LIVE_THRESHOLD,
                        help="活体门槛，默认 0.7")
    enroll.add_argument("--append", action="store_true",
                        help="在已有的人脸库上追加或更新人员")
    enroll.set_defaults(handler=run_enroll)

    recognize = commands.add_parser(
        "recognize", help="对单张图像或图像目录执行批量识别")
    recognize.add_argument("--input", required=True, help="图像文件或目录")
    recognize.add_argument("--db", required=True, help="已生成的人脸库文件路径")
    recognize.add_argument("--output-dir", required=True,
                           help="标注图像和结果表的输出目录")
    recognize.add_argument("--live-threshold", type=float, default=DEFAULT_LIVE_THRESHOLD,
                           help="活体门槛，默认 0.7")
    recognize.add_argument("--identity-threshold", type=float, default=DEFAULT_IDENTITY_THRESHOLD,
                           help="身份相似度门槛，默认 0.4")
    recognize.add_argument("--recursive", action="store_true",
                           help="递归读取输入目录")
    recognize.add_argument("--labels", help="可选标签 CSV，列名为 path,label")
    recognize.set_defaults(handler=run_recognize)
    return parser


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    try:
        arguments.handler(arguments)
    except Exception as error:
        print("运行失败：%s" % error, file=sys.stderr)
        sys.exit(1)

