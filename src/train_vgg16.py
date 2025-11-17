from pathlib import Path

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input

import os


def build_data_generators(data_root: Path, img_size=(160, 160), batch_size=8):
    train_dir = data_root / "train"
    val_dir = data_root / "val"
    test_dir = data_root / "test"

    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode="nearest",
    )

    val_test_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input
    )

    train_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="binary",
    )

    val_gen = val_test_datagen.flow_from_directory(
        val_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="binary",
        shuffle=False,
    )

    test_gen = val_test_datagen.flow_from_directory(
        test_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="binary",
        shuffle=False,
    )

    print("[INFO] Class indices:", train_gen.class_indices)
    return train_gen, val_gen, test_gen


def build_vgg16_model(input_shape=(160, 160, 3)):
    base_model = VGG16(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape
    )

    # Freeze convolutional base
    for layer in base_model.layers:
        layer.trainable = False

    x = base_model.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs=base_model.input, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )

    model.summary()
    return model


def main():
    ROOT = Path(__file__).resolve().parent.parent
    DATA_ROOT = ROOT / "data" / "chest_xray"
    MODELS_DIR = ROOT / "models"
    MODELS_DIR.mkdir(exist_ok=True)

    img_size = (160, 160)
    batch_size = 8

    train_gen, val_gen, test_gen = build_data_generators(
        DATA_ROOT, img_size=img_size, batch_size=batch_size
    )

    model = build_vgg16_model(input_shape=img_size + (3,))

    # Callbacks
    checkpoint_path = MODELS_DIR / "vgg16_pneumonia_best.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_auc",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc",
            mode="max",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    epochs = 5  # you can increase later if you have time/GPU

    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=callbacks,
    )

    # Evaluate on test set
    print("[INFO] Evaluating on test set...")
    test_loss, test_acc, test_auc = model.evaluate(test_gen)
    print(f"[RESULTS] Test Loss: {test_loss:.4f}  |  Test Acc: {test_acc:.4f}  |  Test AUC: {test_auc:.4f}")

    # Save final model
    final_path = MODELS_DIR / "vgg16_pneumonia_final.h5"
    model.save(final_path)
    print(f"[INFO] Saved final model to: {final_path}")


if __name__ == "__main__":
    main()
