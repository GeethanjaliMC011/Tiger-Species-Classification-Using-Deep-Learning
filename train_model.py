import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# === [1] Path Setup ===

# These paths are relative to your root project folder:
# C:\Users\thris\Desktop\project_folder\
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# Dataset folder paths
TRAIN_DIR = os.path.join(BASE_DIR, "dataset", "train")
VAL_DIR   = os.path.join(BASE_DIR, "dataset", "val")
TEST_DIR  = os.path.join(BASE_DIR, "dataset", "test")

# Model output path
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "tiger_classifier_model.h5")

# === [2] Training Parameters ===
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10
NUM_CLASSES = 2  # Bengal and Amur tigers

# === [3] Data Loaders ===
train_gen = ImageDataGenerator(rescale=1./255)
val_gen   = ImageDataGenerator(rescale=1./255)
test_gen  = ImageDataGenerator(rescale=1./255)

train_data = train_gen.flow_from_directory(
    TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical'
)

val_data = val_gen.flow_from_directory(
    VAL_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical'
)

test_data = test_gen.flow_from_directory(
    TEST_DIR, target_size=IMG_SIZE, batch_size=1, class_mode='categorical', shuffle=False
)

# === [4] Build CNN Model ===
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(NUM_CLASSES, activation='softmax')
])

model.compile(optimizer=Adam(), loss='categorical_crossentropy', metrics=['accuracy'])

# === [5] Train the Model ===
history = model.fit(train_data, validation_data=val_data, epochs=EPOCHS)

# === [6] Evaluate the Model ===
loss, accuracy = model.evaluate(test_data)
print(f"\n✅ Final Test Accuracy: {accuracy * 100:.2f}%")

# === [7] Sample Predictions ===
predictions = model.predict(test_data)
predicted_classes = np.argmax(predictions, axis=1)
true_classes = test_data.classes
class_labels = list(test_data.class_indices.keys())

print("\n🧪 Sample Predictions:")
for i in range(min(5, len(test_data.filenames))):
    print(f"Image: {test_data.filenames[i]}")
    print(f" - True: {class_labels[true_classes[i]]}")
    print(f" - Predicted: {class_labels[predicted_classes[i]]}")
    print("---")

# === [8] Save the Model ===
os.makedirs(MODEL_DIR, exist_ok=True)
model.save(MODEL_PATH)
print(f"\n💾 Model saved at: {MODEL_PATH}")
