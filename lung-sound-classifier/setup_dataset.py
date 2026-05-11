"""
setup_dataset.py
Organizes your lung sound .wav files into class folders for training.

Your files follow the pattern:
    BP101_Asthma,E W,P L M,12,F.wav
    BP11_Heart Failure,C,P L L,53,M.wav
    BP100_N,N,P R M,70,F.wav

USAGE:
  1. Extract First.zip, Second.zip, Third.zip into one folder
     Example: Put all .wav files into  C:\\Users\\HP\\Downloads\\all_audio\\

  2. Run:
     python setup_dataset.py --source "C:\\Users\\HP\\Downloads\\all_audio"

  This creates:
     dataset/
     ├── Asthma/           (141 files)
     ├── Bronchiectasis/   (9 files)
     ├── COPD/             (27 files)
     ├── Heart_Failure/    (63 files)
     ├── Lung_Fibrosis/    (12 files)
     ├── Normal/           (105 files)
     ├── Pleural_Effusion/ (6 files)
     └── Pneumonia/        (15 files)
"""

import os
import sys
import shutil
import argparse


def map_disease(raw_label):
    """Map raw disease label from filename to standard folder name."""
    label = raw_label.strip().lower()

    mapping = {
        'n': 'Normal',
        'asthma': 'Asthma',
        'asthma and lung fibrosis': 'Asthma',
        'heart failure': 'Heart_Failure',
        'heart failure + copd': 'Heart_Failure',
        'heart failure + lung fibrosis': 'Heart_Failure',
        'copd': 'COPD',
        'pneumonia': 'Pneumonia',
        'plueral effusion': 'Pleural_Effusion',
        'pleural effusion': 'Pleural_Effusion',
        'bron': 'Bronchiectasis',
        'bronchiectasis': 'Bronchiectasis',
        'lung fibrosis': 'Lung_Fibrosis',
    }

    return mapping.get(label, None)


def organize(source_dir, output_dir='dataset'):
    """Organize .wav files from source directory into class folders."""

    print("=" * 55)
    print("  Lung Sound Dataset Organizer")
    print("=" * 55)

    if not os.path.isdir(source_dir):
        print(f"\n  ERROR: Folder not found: {source_dir}")
        sys.exit(1)

    # Find all .wav files (also check subdirectories)
    wav_files = []
    for root, dirs, files in os.walk(source_dir):
        for f in files:
            if f.lower().endswith('.wav'):
                wav_files.append((root, f))

    print(f"\n  Found {len(wav_files)} .wav files")

    if len(wav_files) == 0:
        print(f"  ERROR: No .wav files found in {source_dir}")
        sys.exit(1)

    stats = {}
    skipped = []

    for folder, filename in wav_files:
        # Extract disease from filename: ID_Disease,rest.wav
        parts = filename.split('_', 1)
        if len(parts) < 2:
            skipped.append(filename)
            continue

        raw_label = parts[1].split(',')[0].strip()
        disease = map_disease(raw_label)

        if disease is None:
            skipped.append(f"{filename} (label: {raw_label})")
            continue

        # Create class folder
        dest_dir = os.path.join(output_dir, disease)
        os.makedirs(dest_dir, exist_ok=True)

        # Copy file (handle duplicates)
        src_path = os.path.join(folder, filename)
        dst_path = os.path.join(dest_dir, filename)
        if os.path.exists(dst_path):
            base, ext = os.path.splitext(filename)
            dst_path = os.path.join(dest_dir, f"{base}_dup{ext}")

        shutil.copy2(src_path, dst_path)
        stats[disease] = stats.get(disease, 0) + 1

    # Print results
    print("\n" + "-" * 55)
    total = 0
    for disease in sorted(stats.keys()):
        count = stats[disease]
        total += count
        bar = '█' * (count // 3)
        print(f"  {disease:20s} {count:4d} files  {bar}")

    print(f"\n  Total organized: {total} files")

    if skipped:
        print(f"  Skipped: {len(skipped)} files")
        for s in skipped[:5]:
            print(f"    - {s}")

    print(f"\n  Output folder: {os.path.abspath(output_dir)}/")
    print(f"\n  Next step — train the model:")
    print(f"  python train.py --data_dir {output_dir} --epochs 30")
    print("=" * 55)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Organize lung sound dataset')
    parser.add_argument('--source', type=str, required=True,
                        help='Folder containing .wav files')
    parser.add_argument('--output', type=str, default='dataset',
                        help='Output folder (default: dataset)')
    args = parser.parse_args()
    organize(args.source, args.output)
