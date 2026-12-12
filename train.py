
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# -------------------------------
# 1. PROJECT CONFIGURATION
# -------------------------------

PROJECT_DIR = Path(__file__).parent
DATASET_DIR = PROJECT_DIR / "dataset"
MODEL_DIR = PROJECT_DIR / "model"

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 5
SEED = 42

MODEL_DIR.mkdir(exist_ok=True)

# -------------------------------
# 2. LOAD DATASET
# -------------------------------

print("Loading PCB dataset...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / "train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=True,
    seed=SEED
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / "val",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)

class_names = train_ds.class_names

print("Classes:", class_names)

if class_names != ["Defective", "Non_Defective"]:
    raise ValueError(f"Unexpected class order: {class_names}")

# Improve data loading performance
AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

# -------------------------------
# 3. DATA AUGMENTATION
# -------------------------------

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.05),
    tf.keras.layers.RandomZoom(0.08)
])

# -------------------------------
# 4. LOAD MOBILENETV2
# -------------------------------

print("\nLoading MobileNetV2...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

# Freeze pretrained layers
base_model.trainable = False

# -------------------------------
# 5. BUILD CLASSIFICATION MODEL
# -------------------------------

inputs = tf.keras.Input(shape=(224, 224, 3))

x = augmentation(inputs)

x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

x = base_model(x, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dropout(0.25)(x)

outputs = tf.keras.layers.Dense(
    1,
    activation="sigmoid"
)(x)

model = tf.keras.Model(inputs, outputs)

# -------------------------------
# 6. COMPILE MODEL
# -------------------------------

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -------------------------------
# 7. TRAIN MODEL
# -------------------------------

print("\nStarting MobileNetV2 training...")

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True
    )
]

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# -------------------------------
# 8. EVALUATE MODEL
# -------------------------------

print("\nEvaluating model...")

y_true = []
y_prob = []

for images, labels in val_ds:
    predictions = model.predict(images, verbose=0)

    y_prob.extend(predictions.reshape(-1))
    y_true.extend(labels.numpy().reshape(-1).astype(int))

y_true = np.array(y_true)
y_pred = (np.array(y_prob) >= 0.5).astype(int)

accuracy = accuracy_score(y_true, y_pred)

print("\nValidation Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=class_names,
    zero_division=0
)

print(report)

matrix = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

print("\nConfusion Matrix:")
print(matrix)

# -------------------------------
# 9. SAVE MODEL AND RESULTS
# -------------------------------

model.save(MODEL_DIR / "pcb_model.keras")

with open(MODEL_DIR / "class_names.json", "w") as f:
    json.dump(class_names, f)

metrics = {
    "validation_accuracy": float(accuracy),
    "confusion_matrix": matrix.tolist(),
    "classification_report": classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=class_names,
        output_dict=True,
        zero_division=0
    ),
    "epochs_completed": len(history.history["loss"]),
    "class_names": class_names
}

with open(MODEL_DIR / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\n================================")
print("PCB MODEL TRAINING COMPLETED!")
print("================================")

print("Model saved at:", MODEL_DIR / "pcb_model.keras")
print("Validation accuracy:", round(accuracy * 100, 2), "%")
