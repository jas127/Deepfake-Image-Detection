import mimetypes

import gradio as gr
from PIL import Image

from inference.predictor import (
    VIDEO_FRAME_COUNT,
    format_label,
    predict_pil_image,
    predict_video_path,
)


def predict_file(file_obj):
    if file_obj is None:
        return "⚠️ No file selected", "", None, ""

    path = file_obj.name
    mime, _ = mimetypes.guess_type(path)

    try:
        if mime and mime.startswith("image"):
            image = Image.open(path).convert("RGB")
            label, confidence, probs, preview = predict_pil_image(image)
            details = f"Real: {probs['real'] * 100:.1f}% | Fake: {probs['fake'] * 100:.1f}%"
            return format_label(label), f"{confidence * 100:.2f}%", preview, details

        if mime and mime.startswith("video"):
            label, confidence, probs, preview = predict_video_path(path)
            details = (
                f"Analyzed {VIDEO_FRAME_COUNT} frames — Real: {probs['real'] * 100:.1f}% | "
                f"Fake: {probs['fake'] * 100:.1f}%"
            )
            return format_label(label, video=True), f"{confidence * 100:.2f}%", preview, details

        return "Unsupported file type", "", None, ""
    except Exception as exc:
        return f"❌ Error: {exc}", "", None, ""


with gr.Blocks(title="Deepfake Detector") as demo:
    gr.Markdown(
        "## 🧠 Deepfake Detector\n"
        "Upload an image or video to analyze authenticity.\n\n"
        "Uses a pre-trained vision model (no local training needed), "
        "with face-focused cropping and multi-frame video averaging for better accuracy."
    )

    file_input = gr.File(
        label="Drop File Here",
        file_types=[".jpg", ".jpeg", ".png", ".mp4", ".mov"],
    )

    with gr.Row():
        prediction = gr.Textbox(label="Prediction", interactive=False)
        confidence = gr.Textbox(label="Confidence (%)", interactive=False)

    details = gr.Textbox(label="Score Breakdown", interactive=False)
    preview = gr.Image(label="Analyzed Region", interactive=False)

    file_input.change(
        fn=predict_file,
        inputs=file_input,
        outputs=[prediction, confidence, preview, details],
    )

if __name__ == "__main__":
    demo.launch()
