"""
preprocess.py
Audio preprocessing pipeline for lung sound classification.
Steps: Load → Resample → Denoise → Normalize → Snippet → Augment → Mel Spectrogram

Enhanced for SMALL DATASETS:
  - Overlapping snippets (50% overlap) to generate more samples
  - Audio augmentation (noise, pitch shift, time stretch, volume)
  - Spectrogram augmentation (frequency/time masking — SpecAugment)
"""

import numpy as np
import librosa
import os
from PIL import Image


# ── Configuration ──────────────────────────────────────────────
SAMPLE_RATE = 22050        # Standard sample rate
SNIPPET_DURATION = 5       # seconds per snippet
SNIPPET_OVERLAP = 0.5      # 50% overlap between snippets
N_MELS = 128              # Mel frequency bands
HOP_LENGTH = 512          # STFT hop length
N_FFT = 2048              # FFT window size
IMG_HEIGHT = 128           # Spectrogram image height
IMG_WIDTH = 128            # Spectrogram image width


def load_audio(file_path):
    """Load audio file and resample to standard rate."""
    audio, sr = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)
    return audio, sr


def remove_silence(audio, top_db=25):
    """Remove silent portions from audio signal."""
    intervals = librosa.effects.split(audio, top_db=top_db)
    if len(intervals) == 0:
        return audio
    non_silent = np.concatenate([audio[start:end] for start, end in intervals])
    return non_silent


def normalize_audio(audio):
    """Normalize audio amplitude to [-1, 1] range."""
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val
    return audio


def create_snippets(audio, sr=SAMPLE_RATE, duration=SNIPPET_DURATION, overlap=0.0):
    """
    Split audio into fixed-length snippets with optional overlap.
    Overlap=0.5 means 50% overlap, generating ~2x more snippets.
    """
    snippet_length = int(sr * duration)
    step = int(snippet_length * (1 - overlap))
    if step < 1:
        step = 1
    snippets = []

    if len(audio) < snippet_length:
        padded = np.zeros(snippet_length)
        padded[:len(audio)] = audio
        snippets.append(padded)
    else:
        start = 0
        while start + snippet_length <= len(audio):
            snippets.append(audio[start:start + snippet_length])
            start += step

        remaining = len(audio) - start
        if remaining > snippet_length * 0.4:
            last_snippet = np.zeros(snippet_length)
            last_snippet[:remaining] = audio[start:start + remaining]
            snippets.append(last_snippet)

    return snippets


# ── Audio Augmentation ─────────────────────────────────────────

def augment_audio_noise(audio, noise_factor=0.005):
    """Add random Gaussian noise."""
    noise = np.random.normal(0, noise_factor, len(audio))
    return audio + noise


def augment_audio_pitch(audio, sr=SAMPLE_RATE):
    """Shift pitch by -2 to +2 semitones."""
    n_steps = np.random.uniform(-2, 2)
    return librosa.effects.pitch_shift(y=audio, sr=sr, n_steps=n_steps)


def augment_audio_stretch(audio):
    """Time-stretch by 0.85x to 1.15x speed."""
    rate = np.random.uniform(0.85, 1.15)
    stretched = librosa.effects.time_stretch(y=audio, rate=rate)
    target_len = len(audio)
    if len(stretched) > target_len:
        stretched = stretched[:target_len]
    elif len(stretched) < target_len:
        padded = np.zeros(target_len)
        padded[:len(stretched)] = stretched
        stretched = padded
    return stretched


def augment_audio_volume(audio):
    """Randomly scale volume by 0.7x to 1.3x."""
    factor = np.random.uniform(0.7, 1.3)
    return audio * factor


def apply_audio_augmentation(audio, sr=SAMPLE_RATE):
    """Apply 1-2 random augmentations to an audio snippet."""
    augmentations = [
        lambda a: augment_audio_noise(a),
        lambda a: augment_audio_pitch(a, sr),
        lambda a: augment_audio_stretch(a),
        lambda a: augment_audio_volume(a),
    ]

    num_augs = np.random.randint(1, 3)
    chosen = np.random.choice(len(augmentations), size=num_augs, replace=False)

    for idx in chosen:
        try:
            audio = augmentations[idx](audio)
        except Exception:
            pass

    return audio


# ── Spectrogram Augmentation (SpecAugment) ─────────────────────

def augment_spectrogram(spec):
    """
    SpecAugment: randomly mask frequency bands and time steps.
    Helps the model generalize instead of memorizing.
    """
    augmented = spec.copy()
    h, w = augmented.shape[:2]

    # Frequency mask
    if np.random.random() > 0.5:
        mask_size = np.random.randint(5, max(6, h // 5))
        start = np.random.randint(0, h - mask_size)
        augmented[start:start + mask_size, :, :] = 0

    # Time mask
    if np.random.random() > 0.5:
        mask_size = np.random.randint(5, max(6, w // 5))
        start = np.random.randint(0, w - mask_size)
        augmented[:, start:start + mask_size, :] = 0

    return augmented


# ── Mel Spectrogram Generation ─────────────────────────────────

def audio_to_mel_spectrogram(audio, sr=SAMPLE_RATE):
    """
    Convert audio snippet to log-mel spectrogram.
    Returns a 3-channel image of shape (IMG_HEIGHT, IMG_WIDTH, 3).
    """
    mel_spec = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_mels=N_MELS,
        n_fft=N_FFT, hop_length=HOP_LENGTH, power=2.0
    )

    log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)

    # Normalize to [0, 1]
    log_mel_spec = (log_mel_spec - log_mel_spec.min())
    max_val = log_mel_spec.max()
    if max_val > 0:
        log_mel_spec = log_mel_spec / max_val

    # Resize to target dimensions
    img = Image.fromarray((log_mel_spec * 255).astype(np.uint8))
    img = img.resize((IMG_WIDTH, IMG_HEIGHT), Image.Resampling.BILINEAR)
    spec_resized = np.array(img).astype(np.float32) / 255.0

    # Convert to 3-channel
    spec_3ch = np.stack([spec_resized] * 3, axis=-1)
    return spec_3ch


# ── Main Preprocessing Functions ───────────────────────────────

def preprocess_audio_file(file_path):
    """
    Preprocessing for INFERENCE (no augmentation).
    Returns list of mel spectrogram images ready for CNN input.
    """
    audio, sr = load_audio(file_path)
    audio = remove_silence(audio)
    audio = normalize_audio(audio)
    snippets = create_snippets(audio, sr, overlap=0.0)

    spectrograms = []
    for snippet in snippets:
        mel_img = audio_to_mel_spectrogram(snippet, sr)
        spectrograms.append(mel_img)

    return np.array(spectrograms)


def preprocess_for_training(data_dir, classes, augment=True, num_augments=3):
    """
    Preprocess entire training dataset WITH augmentation.
    Expects folder structure: data_dir/class_name/*.wav

    For small datasets (10-30 files per class):
      - 50% overlapping snippets → ~2x more snippets
      - 3 augmented copies per snippet → ~4x more total
      - Combined: ~8x data multiplication

    Args:
        data_dir: Path to dataset root folder
        classes: List of class names
        augment: Whether to apply augmentation (True for training)
        num_augments: Augmented copies per original snippet

    Returns:
        X: numpy array of spectrograms (N, 128, 128, 3)
        y: numpy array of labels (N,)
    """
    X = []
    y = []

    for class_idx, class_name in enumerate(classes):
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_dir):
            print(f"  Warning: Directory not found - {class_dir}")
            continue

        audio_files = [f for f in os.listdir(class_dir)
                       if f.endswith(('.wav', '.mp3', '.ogg', '.flac', '.m4a'))]

        print(f"  Processing {class_name}: {len(audio_files)} files")
        class_count = 0

        for filename in audio_files:
            file_path = os.path.join(class_dir, filename)
            try:
                audio, sr = load_audio(file_path)
                audio = remove_silence(audio)
                audio = normalize_audio(audio)

                # Overlapping snippets for more data
                snippets = create_snippets(audio, sr, overlap=SNIPPET_OVERLAP)

                for snippet in snippets:
                    # Original (non-augmented)
                    mel_img = audio_to_mel_spectrogram(snippet, sr)
                    X.append(mel_img)
                    y.append(class_idx)
                    class_count += 1

                    # Augmented copies
                    if augment:
                        for _ in range(num_augments):
                            aug_snippet = apply_audio_augmentation(snippet, sr)
                            aug_mel = audio_to_mel_spectrogram(aug_snippet, sr)
                            aug_mel = augment_spectrogram(aug_mel)
                            X.append(aug_mel)
                            y.append(class_idx)
                            class_count += 1

            except Exception as e:
                print(f"    Error processing {filename}: {e}")

        print(f"    → {class_count} total samples for {class_name}")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)

    # Shuffle
    indices = np.random.permutation(len(X))
    X = X[indices]
    y = y[indices]

    print(f"\n  Total training samples: {len(X)}")
    print(f"  Shape: X={X.shape}, y={y.shape}")

    # Print class distribution
    unique, counts = np.unique(y, return_counts=True)
    for cls_idx, count in zip(unique, counts):
        print(f"    {classes[cls_idx]}: {count} samples")

    return X, y
