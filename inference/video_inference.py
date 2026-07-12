import os

from inference.predictor import predict_video_path


video_folder = "videos_to_predict"
if not os.path.isdir(video_folder):
    print(f"Create a '{video_folder}' folder and add .mp4 files to analyze.")
    raise SystemExit(1)

for vid in sorted(os.listdir(video_folder)):
    if not vid.lower().endswith(".mp4"):
        continue
    path = os.path.join(video_folder, vid)
    try:
        label, confidence, probs, _ = predict_video_path(path)
        verdict = "FAKE" if label == "fake" else "REAL"
        print(
            f"{vid}: {verdict} ({confidence * 100:.1f}%) | "
            f"Real: {probs['real']:.3f}, Fake: {probs['fake']:.3f}"
        )
    except Exception as exc:
        print(f"{vid}: error — {exc}")
