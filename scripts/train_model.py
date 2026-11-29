#!/usr/bin/env python3
"""
train_model.py – Train a classroom behavior classifier.

Dataset structure:
    dataset/
        PHONE/
            img001.jpg ...
        SLEEP/
            img002.jpg ...
        TALKATIVE/
            ...
        CONFUSION/
            ...
        BOREDOM/
            ...
        ATTENTIVE/
            ...

Outputs:
    models/behavior_model.h5 (full model)
    models/behavior_labels.txt (one label per line)
"""

import os
import sys
import argparse
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to dataset root")
    parser.add_argument("--output", default="models", help="Output directory")
    return parser.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)

    # Data generators
    train_datagen = ImageDataGenerator(
        rescale=1.0/255,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        validation_split=0.2,
    )

    train_generator = train_datagen.flow_from_directory(
        args.data,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        shuffle=True,
    )

    val_generator = train_datagen.flow_from_directory(
        args.data,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False,
    )

    num_classes = len(train_generator.class_indices)
    print(f"Detected {num_classes} classes: {train_generator.class_indices}")

    # Save class labels
    labels_path = os.path.join(args.output, "behavior_labels.txt")
    with open(labels_path, "w") as f:
        for label in train_generator.class_indices.keys():
            f.write(label + "\n")

    # Build model (MobileNetV2 backbone)
    base_model = keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,),
        include_top=False,
        weights='imagenet',
    )
    base_model.trainable = False  # freeze for transfer learning

    model = keras.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax'),
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )

    # Training
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=val_generator,
    )

    # Unfreeze for fine-tuning
    base_model.trainable = True
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )

    history_fine = model.fit(
        train_generator,
        epochs=5,
        validation_data=val_generator,
    )

    model.save(os.path.join(args.output, "behavior_model.h5"))
    print(f"Model saved to {args.output}/behavior_model.h5")

if __name__ == "__main__":
    main()