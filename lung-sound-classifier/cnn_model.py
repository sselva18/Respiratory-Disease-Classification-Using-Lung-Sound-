"""
cnn_model.py
Lightweight Inception-inspired CNN for respiratory disease classification.
Based on the RDLINet architecture concept from the IEEE base paper.
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers


def inception_block(x, filters_1x1, filters_3x3, filters_5x5, name_prefix="inception"):
    """
    Inception block: parallel convolutions with different kernel sizes.
    Captures multi-scale features simultaneously:
      - 1x1: fine-grained point features
      - 3x3: medium-scale patterns (crackle bursts)
      - 5x5: large-scale patterns (wheeze bands)
    """

    # Branch 1: 1x1 convolution
    branch1 = layers.Conv2D(
        filters_1x1, (1, 1), padding='same', activation='relu',
        kernel_regularizer=regularizers.l2(1e-4),
        name=f"{name_prefix}_1x1"
    )(x)

    # Branch 2: 1x1 reduction → 3x3 convolution
    branch2 = layers.Conv2D(
        filters_3x3 // 2, (1, 1), padding='same', activation='relu',
        kernel_regularizer=regularizers.l2(1e-4),
        name=f"{name_prefix}_3x3_reduce"
    )(x)
    branch2 = layers.Conv2D(
        filters_3x3, (3, 3), padding='same', activation='relu',
        kernel_regularizer=regularizers.l2(1e-4),
        name=f"{name_prefix}_3x3"
    )(branch2)

    # Branch 3: 1x1 reduction → 5x5 convolution
    branch3 = layers.Conv2D(
        filters_5x5 // 2, (1, 1), padding='same', activation='relu',
        kernel_regularizer=regularizers.l2(1e-4),
        name=f"{name_prefix}_5x5_reduce"
    )(x)
    branch3 = layers.Conv2D(
        filters_5x5, (5, 5), padding='same', activation='relu',
        kernel_regularizer=regularizers.l2(1e-4),
        name=f"{name_prefix}_5x5"
    )(branch3)

    # Branch 4: MaxPool → 1x1 convolution
    branch4 = layers.MaxPooling2D(
        (3, 3), strides=(1, 1), padding='same',
        name=f"{name_prefix}_pool"
    )(x)
    branch4 = layers.Conv2D(
        filters_1x1, (1, 1), padding='same', activation='relu',
        kernel_regularizer=regularizers.l2(1e-4),
        name=f"{name_prefix}_pool_proj"
    )(branch4)

    # Concatenate all branches
    output = layers.Concatenate(name=f"{name_prefix}_concat")(
        [branch1, branch2, branch3, branch4]
    )

    return output


def build_rdlinet(input_shape=(128, 128, 3), num_classes=6):
    """
    Build the lightweight Inception-inspired CNN (RDLINet-style).

    Architecture:
      Input (128x128x3)
      → Conv2D (32 filters, 3x3) + BN + ReLU + MaxPool
      → Conv2D (64 filters, 3x3) + BN + ReLU + MaxPool
      → Inception Block 1 (32, 48, 16)
      → Inception Block 2 (64, 96, 32)
      → MaxPool + Dropout
      → Inception Block 3 (96, 128, 48)
      → GlobalAveragePooling
      → Dense (256) + Dropout
      → Dense (128) + Dropout
      → Softmax Output (num_classes)

    Args:
        input_shape: Shape of input spectrogram images
        num_classes: Number of disease classes

    Returns:
        Compiled Keras model
    """

    inputs = layers.Input(shape=input_shape, name="input_spectrogram")

    # ── Initial Feature Extraction ──────────────────────────────
    x = layers.Conv2D(
        32, (3, 3), padding='same', activation='relu',
        kernel_regularizer=regularizers.l2(1e-4),
        name="conv1"
    )(inputs)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)

    x = layers.Conv2D(
        64, (3, 3), padding='same', activation='relu',
        kernel_regularizer=regularizers.l2(1e-4),
        name="conv2"
    )(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)

    # ── Inception Blocks ────────────────────────────────────────
    x = inception_block(x, filters_1x1=32, filters_3x3=48, filters_5x5=16,
                        name_prefix="inception1")
    x = layers.BatchNormalization(name="bn3")(x)

    x = inception_block(x, filters_1x1=64, filters_3x3=96, filters_5x5=32,
                        name_prefix="inception2")
    x = layers.BatchNormalization(name="bn4")(x)
    x = layers.MaxPooling2D((2, 2), name="pool3")(x)
    x = layers.Dropout(0.3, name="dropout1")(x)

    x = inception_block(x, filters_1x1=96, filters_3x3=128, filters_5x5=48,
                        name_prefix="inception3")
    x = layers.BatchNormalization(name="bn5")(x)

    # ── Classification Head ─────────────────────────────────────
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)

    x = layers.Dense(
        256, activation='relu',
        kernel_regularizer=regularizers.l2(1e-4),
        name="dense1"
    )(x)
    x = layers.Dropout(0.5, name="dropout2")(x)

    x = layers.Dense(
        128, activation='relu',
        kernel_regularizer=regularizers.l2(1e-4),
        name="dense2"
    )(x)
    x = layers.Dropout(0.4, name="dropout3")(x)

    # Output layer with softmax for multi-class classification
    outputs = layers.Dense(
        num_classes, activation='softmax', name="output"
    )(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="RDLINet")

    return model


def compile_model(model, learning_rate=0.001):
    """Compile model with Adam optimizer and categorical crossentropy."""
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


def get_model_summary(model):
    """Print model summary."""
    model.summary()
    total_params = model.count_params()
    print(f"\nTotal Parameters: {total_params:,}")
    print(f"Model Size (approx): {total_params * 4 / (1024*1024):.2f} MB")


# ── Quick test ──────────────────────────────────────────────────
if __name__ == "__main__":
    model = build_rdlinet(input_shape=(128, 128, 3), num_classes=6)
    model = compile_model(model)
    get_model_summary(model)
