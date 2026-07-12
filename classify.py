import argparse

from PIL import Image

from inference.predictor import predict_pil_image


def predict_image(image_path: str) -> None:
    image = Image.open(image_path).convert("RGB")
    label, confidence, probs, preview = predict_pil_image(image)
    print(f"\n🧠 Prediction: {label.upper()}")
    print(f"Confidence: {confidence * 100:.2f}%")
    print(f"Real: {probs['real']:.3f} | Fake: {probs['fake']:.3f}")
    if preview.size != image.size:
        print("Used face-focused crop for analysis.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path", help="Path to image file (.jpg/.png)")
    args = parser.parse_args()
    predict_image(args.image_path)
