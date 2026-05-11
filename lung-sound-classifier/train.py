"""
train.py
Training script for the lung sound classification CNN model.

DATASET STRUCTURE REQUIRED:
    dataset/
    ├── Asthma/
    │   ├── audio1.wav
    │   ├── audio2.wav
    │   └── ...
    ├── COPD/
    │   ├── audio1.wav
    │   └── ...
    ├── Heart_Failure/
    │   ├── audio1.wav
    │   └── ...
    ├── Pleural_Effusion/
    │   ├── audio1.wav
    │   └── ...
    ├── Pneumonia/
    │   ├── audio1.wav
    │   └── ...
    └── Normal/
        ├── audio1.wav
        └── ...

USAGE:
    python train.py --data_dir dataset --epochs 50 --batch_size 32
"""

import os
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from datetime import datetime

import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

from preprocess import preprocess_for_training
from cnn_model import build_rdlinet, compile_model


# ── Disease Classes ─────────────────────────────────────────────
# These are auto-detected from dataset folder at runtime.
# Fallback list used only if detection fails.
ALL_POSSIBLE_CLASSES = [
    "Asthma",
    "COPD",
    "Heart_Failure",
    "Normal",
    "Pleural_Effusion",
    "Pneumonia"
]


def detect_classes(data_dir):
    """Auto-detect disease classes from dataset folder names."""
    if not os.path.isdir(data_dir):
        print(f"ERROR: Dataset directory '{data_dir}' not found!")
        sys.exit(1)

    classes = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
        and not d.startswith('.')
    ])

    if len(classes) < 2:
        print(f"ERROR: Need at least 2 class folders in '{data_dir}', found {len(classes)}")
        sys.exit(1)

    return classes


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train lung sound classification model"
    )
    parser.add_argument(
        '--data_dir', type=str, default='dataset',
        help='Path to dataset directory (default: dataset)'
    )
    parser.add_argument(
        '--epochs', type=int, default=50,
        help='Number of training epochs (default: 50)'
    )
    parser.add_argument(
        '--batch_size', type=int, default=32,
        help='Training batch size (default: 32)'
    )
    parser.add_argument(
        '--learning_rate', type=float, default=0.0005,
        help='Initial learning rate (default: 0.0005)'
    )
    parser.add_argument(
        '--output_dir', type=str, default='model',
        help='Directory to save trained model (default: model)'
    )
    return parser.parse_args()


def plot_training_history(history, output_dir):
    """Save training accuracy and loss plots."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy plot
    ax1.plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
    ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend(fontsize=12)
    ax1.grid(True, alpha=0.3)

    # Loss plot
    ax2.plot(history.history['loss'], label='Train Loss', linewidth=2)
    ax2.plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend(fontsize=12)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_history.png'), dpi=150)
    plt.close()
    print(f"Training plots saved to {output_dir}/training_history.png")


def plot_confusion_matrix(y_true, y_pred, class_names, output_dir):
    """Save confusion matrix visualization."""
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    ax.set_title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.colorbar(im, ax=ax)

    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(class_names, rotation=45, ha='right', fontsize=10)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(class_names, fontsize=10)

    # Add text annotations
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center", fontsize=12,
                    color="white" if cm[i, j] > thresh else "black")

    ax.set_ylabel('True Label', fontsize=12)
    ax.set_xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'), dpi=150)
    plt.close()
    print(f"Confusion matrix saved to {output_dir}/confusion_matrix.png")


def train():
    """Main training function."""
    args = parse_arguments()

    # Auto-detect classes from dataset folder
    CLASS_NAMES = detect_classes(args.data_dir)
    NUM_CLASSES = len(CLASS_NAMES)

    print("=" * 60)
    print("  Lung Sound Classification - Model Training")
    print("=" * 60)
    print(f"  Dataset:       {args.data_dir}")
    print(f"  Epochs:        {args.epochs}")
    print(f"  Batch Size:    {args.batch_size}")
    print(f"  Learning Rate: {args.learning_rate}")
    print(f"  Output:        {args.output_dir}")
    print(f"  Classes ({NUM_CLASSES}):  {CLASS_NAMES}")
    print("=" * 60)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # ── Step 1: Preprocess Dataset ──────────────────────────────
    print("\n[1/5] Preprocessing audio files...")
    X, y = preprocess_for_training(args.data_dir, CLASS_NAMES)

    if len(X) == 0:
        print("\nERROR: No data found! Check your dataset directory structure.")
        print(f"Expected folders inside '{args.data_dir}':")
        for cls in CLASS_NAMES:
            print(f"  {args.data_dir}/{cls}/")
        sys.exit(1)

    # ── Step 2: Split Dataset ───────────────────────────────────
    print("\n[2/5] Splitting dataset (70% train, 15% val, 15% test)...")

    # Convert labels to one-hot encoding
    y_onehot = to_categorical(y, num_classes=NUM_CLASSES)

    # First split: 85% train+val, 15% test
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y_onehot, test_size=0.15, random_state=42, stratify=y
    )

    # Second split: ~82% train, ~18% val (of trainval) → ~70% and ~15% overall
    y_trainval_labels = np.argmax(y_trainval, axis=1)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.176, random_state=42,
        stratify=y_trainval_labels
    )

    print(f"  Train:      {X_train.shape[0]} samples")
    print(f"  Validation: {X_val.shape[0]} samples")
    print(f"  Test:       {X_test.shape[0]} samples")

    # ── Step 3: Build Model ─────────────────────────────────────
    print("\n[3/5] Building RDLINet model...")
    model = build_rdlinet(
        input_shape=(128, 128, 3),
        num_classes=NUM_CLASSES
    )
    model = compile_model(model, learning_rate=args.learning_rate)
    model.summary()

    # ── Step 4: Train Model ─────────────────────────────────────
    print("\n[4/5] Training model...")

    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=os.path.join(args.output_dir, 'best_model.keras'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]

    # Compute class weights to handle imbalanced data
    y_train_labels = np.argmax(y_train, axis=1)
    class_weights_array = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train_labels),
        y=y_train_labels
    )
    class_weight_dict = {i: w for i, w in enumerate(class_weights_array)}
    print(f"  Class weights: {class_weight_dict}")

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        class_weight=class_weight_dict,
        verbose=1
    )

    # ── Step 5: Evaluate Model ──────────────────────────────────
    print("\n[5/5] Evaluating model on test set...")

    # Test set evaluation
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n  Test Loss:     {test_loss:.4f}")
    print(f"  Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

    # Detailed classification report
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)

    print("\nClassification Report:")
    print("-" * 60)
    report = classification_report(
        y_true, y_pred,
        target_names=CLASS_NAMES,
        labels=list(range(NUM_CLASSES)),
        digits=4
    )
    print(report)

    # Save plots
    plot_training_history(history, args.output_dir)
    plot_confusion_matrix(y_true, y_pred, CLASS_NAMES, args.output_dir)

    # ── Save Final Model and Config ─────────────────────────────
    final_model_path = os.path.join(args.output_dir, 'lung_sound_model.keras')
    model.save(final_model_path)
    print(f"\nModel saved to: {final_model_path}")

    # Save class names and config
    config = {
        "class_names": CLASS_NAMES,
        "num_classes": NUM_CLASSES,
        "input_shape": [128, 128, 3],
        "sample_rate": 22050,
        "snippet_duration": 5,
        "n_mels": 128,
        "test_accuracy": float(test_accuracy),
        "test_loss": float(test_loss),
        "trained_on": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    config_path = os.path.join(args.output_dir, 'model_config.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"Config saved to: {config_path}")

    print("\n" + "=" * 60)
    print("  Training Complete!")
    print("=" * 60)


if __name__ == "__main__":
    train()
