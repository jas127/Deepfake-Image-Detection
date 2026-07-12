"""Lightweight deepfake inference using a pre-trained Hugging Face model.

No local training required — downloads weights once on first run.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageOps

HF_MODEL_ID = "dima806/deepfake_vs_real_image_detection"
VIDEO_FRAME_COUNT = 8
FACE_PADDING_RATIO = 0.25


@lru_cache(maxsize=1)
def _face_cascade():
    path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    cascade = cv2.CascadeClassifier(path)
    if cascade.empty():
        raise RuntimeError("Failed to load OpenCV face cascade.")
    return cascade


@lru_cache(maxsize=1)
def _classifier():
    from transformers import pipeline

    return pipeline(
        "image-classification",
        model=HF_MODEL_ID,
        device=-1,
    )


def _score_map(results: list[dict]) -> dict[str, float]:
    return {item["label"].lower(): float(item["score"]) for item in results}


def _predict_image(image: Image.Image) -> tuple[str, float, dict[str, float]]:
    clf = _classifier()
    variants = [image, ImageOps.mirror(image)]
    real_scores: list[float] = []
    fake_scores: list[float] = []

    for variant in variants:
        scores = _score_map(clf(variant))
        real_scores.append(scores.get("real", 0.0))
        fake_scores.append(scores.get("fake", 0.0))

    real_prob = float(np.mean(real_scores))
    fake_prob = float(np.mean(fake_scores))
    total = real_prob + fake_prob
    if total > 0:
        real_prob /= total
        fake_prob /= total

    label = "real" if real_prob >= fake_prob else "fake"
    confidence = real_prob if label == "real" else fake_prob
    return label, confidence, {"real": real_prob, "fake": fake_prob}


def _largest_face_crop(image: Image.Image) -> Image.Image | None:
    arr = np.array(image)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    faces = _face_cascade().detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60),
    )
    if len(faces) == 0:
        return None

    x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
    pad_x = int(w * FACE_PADDING_RATIO)
    pad_y = int(h * FACE_PADDING_RATIO)
    left = max(0, x - pad_x)
    top = max(0, y - pad_y)
    right = min(arr.shape[1], x + w + pad_x)
    bottom = min(arr.shape[0], y + h + pad_y)
    return Image.fromarray(arr[top:bottom, left:right])


def predict_pil_image(image: Image.Image) -> tuple[str, float, dict[str, float], Image.Image]:
    image = image.convert("RGB")
    face_crop = _largest_face_crop(image)
    target = face_crop if face_crop is not None else image
    label, confidence, probs = _predict_image(target)
    return label, confidence, probs, target


def _extract_video_frames(video_path: str, num_frames: int = VIDEO_FRAME_COUNT) -> list[Image.Image]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    frames: list[Image.Image] = []

    if total > 1:
        indexes = np.linspace(0, total - 1, num=min(num_frames, total), dtype=int)
        for idx in indexes:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(frame_rgb))
    else:
        while len(frames) < num_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame_rgb))

    cap.release()
    return frames


def predict_video_path(video_path: str) -> tuple[str, float, dict[str, float], Image.Image | None]:
    frames = _extract_video_frames(video_path)
    if not frames:
        raise ValueError("Could not read any frames from the video.")

    real_scores: list[float] = []
    fake_scores: list[float] = []
    preview = frames[len(frames) // 2]

    for frame in frames:
        label, _, probs = predict_pil_image(frame)[:3]
        real_scores.append(probs["real"])
        fake_scores.append(probs["fake"])

    real_prob = float(np.mean(real_scores))
    fake_prob = float(np.mean(fake_scores))
    total = real_prob + fake_prob
    if total > 0:
        real_prob /= total
        fake_prob /= total

    label = "real" if real_prob >= fake_prob else "fake"
    confidence = real_prob if label == "real" else fake_prob
    return label, confidence, {"real": real_prob, "fake": fake_prob}, preview


def format_label(label: str, *, video: bool = False) -> str:
    suffix = " (video avg)" if video else ""
    if label == "real":
        return f"🟢 Real{suffix}"
    return f"🔴 Deepfake{suffix}"
