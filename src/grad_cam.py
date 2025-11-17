from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.vgg16 import preprocess_input


IMG_SIZE = (160, 160)
LAST_CONV_LAYER_NAME = "block5_conv3"  # last conv layer in VGG16 backbone
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]


def load_model(models_dir: Path):
    model_path = models_dir / "vgg16_pneumonia_final.h5"
    print(f"[INFO] Loading model from: {model_path}")
    model = tf.keras.models.load_model(model_path)
    return model


def load_and_preprocess_image(image_path: Path):
    img = load_img(image_path, target_size=IMG_SIZE)
    img_array = img_to_array(img)
    img_batch = np.expand_dims(img_array, axis=0)
    img_batch = preprocess_input(img_batch)
    return img, img_array, img_batch


def make_gradcam_heatmap(model, img_batch, last_conv_layer_name=LAST_CONV_LAYER_NAME):
    # Get the last conv layer
    last_conv_layer = model.get_layer(last_conv_layer_name)

    # Create a model that maps the input image to activations of the last conv
    # layer and the final prediction
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [last_conv_layer.output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_batch)
        pred_index = tf.argmax(predictions[0])
        pred_output = predictions[:, pred_index]

    # Compute gradients of the top predicted class wrt conv outputs
    grads = tape.gradient(pred_output, conv_outputs)

    # Global average pooling on gradients
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]  # (h, w, channels)
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # Normalize between 0 and 1
    heatmap = tf.maximum(heatmap, 0) / tf.reduce_max(heatmap + 1e-8)
    return heatmap.numpy()


def overlay_heatmap(img_array, heatmap, alpha=0.4, cmap="jet"):
    # Resize heatmap to match image
    heatmap_resized = tf.image.resize(
        heatmap[..., np.newaxis],
        (img_array.shape[0], img_array.shape[1])
    )[:, :, 0].numpy()

    heatmap_norm = np.uint8(255 * heatmap_resized)

    cmap = plt.get_cmap(cmap)
    cmap_colors = cmap(np.arange(256))[:, :3]
    colored_heatmap = cmap_colors[heatmap_norm]

    overlay = colored_heatmap * alpha + img_array.astype("float32") / 255.0
    overlay = np.clip(overlay, 0, 1)
    return overlay


def grad_cam_for_image(model, image_path: Path, output_path: Path):
    img, img_array, img_batch = load_and_preprocess_image(image_path)

    preds = model.predict(img_batch)
    prob = float(preds[0][0])
    label_idx = 1 if prob >= 0.5 else 0
    label = CLASS_NAMES[label_idx]

    print(f"[INFO] Predicted {label} with probability {prob:.4f} for {image_path.name}")

    heatmap = make_gradcam_heatmap(model, img_batch)

    overlay = overlay_heatmap(img_array, heatmap)

    # Plot and save
    plt.figure(figsize=(8, 4))

    plt.subplot(1, 2, 1)
    plt.title("Original")
    plt.axis("off")
    plt.imshow(img_array.astype("uint8"))

    plt.subplot(1, 2, 2)
    plt.title(f"Grad-CAM ({label})")
    plt.axis("off")
    plt.imshow(overlay)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"[INFO] Saved Grad-CAM visualization to: {output_path}")


def main():
    ROOT = Path(__file__).resolve().parent.parent
    MODELS_DIR = ROOT / "models"
    PLOTS_DIR = ROOT / "plots"
    PLOTS_DIR.mkdir(exist_ok=True)

    # choose an example – you can change this
    image_path = ROOT / "data" / "chest_xray" / "test" / "PNEUMONIA" / "person1_virus_8.jpeg"
    output_path = PLOTS_DIR / "gradcam_person1_virus_1.png"

    model = load_model(MODELS_DIR)
    grad_cam_for_image(model, image_path, output_path)


if __name__ == "__main__":
    main()
