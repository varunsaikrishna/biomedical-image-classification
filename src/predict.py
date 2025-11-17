from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.vgg16 import preprocess_input


IMG_SIZE = (160, 160)  # match what you used in training
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]  # 0 -> NORMAL, 1 -> PNEUMONIA


def load_model(models_dir: Path):
    model_path = models_dir / "vgg16_pneumonia_final.h5"
    print(f"[INFO] Loading model from: {model_path}")
    model = tf.keras.models.load_model(model_path)
    return model


def prepare_image(image_path: Path):
    img = load_img(image_path, target_size=IMG_SIZE)
    x = img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    return x


def predict_image(model, image_path: Path):
    x = prepare_image(image_path)
    preds = model.predict(x)
    prob = float(preds[0][0])  # sigmoid output
    label_idx = 1 if prob >= 0.5 else 0
    label = CLASS_NAMES[label_idx]

    print(f"\n[RESULT] Image: {image_path}")
    print(f"  Predicted label: {label}")
    print(f"  Pneumonia probability: {prob:.4f} (threshold=0.5)")

    return label, prob


def main():
    ROOT = Path(__file__).resolve().parent.parent
    MODELS_DIR = ROOT / "models"

    # 👉 change this to any test/val image you want to inspect
    sample_image = ROOT / "data" / "chest_xray" / "test" / "PNEUMONIA" / "person1_virus_8.jpeg"

    model = load_model(MODELS_DIR)
    predict_image(model, sample_image)


if __name__ == "__main__":
    main()
