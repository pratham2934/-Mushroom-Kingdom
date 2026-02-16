# train.py (FAST VERSION)

import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

# ---------------- CONFIG ----------------
IMAGE_SIZE = (160, 160)   # smaller = faster
BATCH_SIZE = 32
EPOCHS = 1                # only 1 epoch for testing
TRAIN_DIR = "Dataset/train"
TEST_DIR  = "Dataset/test"
MODEL_OUT = "mushroom.h5"

# ------------- DATA GENERATORS ----------
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    horizontal_flip=True,
    zoom_range=0.2
)

test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

test_gen = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

# --------------- MODEL ------------------
base = MobileNetV2(
    weights=None,                 # NO INTERNET DOWNLOAD
    include_top=False,
    input_shape=IMAGE_SIZE + (3,)
)

for layer in base.layers:
    layer.trainable = False

x = GlobalAveragePooling2D()(base.output)
x = Dense(128, activation='relu')(x)
output = Dense(train_gen.num_classes, activation='softmax')(x)

model = Model(inputs=base.input, outputs=output)

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# --------------- TRAIN ------------------
model.fit(
    train_gen,
    validation_data=test_gen,
    epochs=EPOCHS
)

# --------------- SAVE -------------------
model.save(MODEL_OUT)
print("Model saved as", MODEL_OUT)
