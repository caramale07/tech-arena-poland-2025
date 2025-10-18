"""
Data Exploration Script for TechArena Poland 2025
Analyze the structure of training data files
"""

import struct
import numpy as np

def explore_formal_dataset(file_path, num_samples=10):
    """Explore the TechArena_FormalDataset_EN_TRAIN.dat file"""
    print(f"\n{'='*80}")
    print(f"Exploring: {file_path}")
    print(f"{'='*80}")

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            print(f"Total lines: {len(lines)}")
            print(f"\nFirst {num_samples} samples:")
            for i, line in enumerate(lines[:num_samples]):
                parts = line.strip().split('\t')
                if len(parts) == 3:
                    print(f"\nSample {i+1}:")
                    print(f"  Sentence 1: {parts[0][:100]}...")
                    print(f"  Sentence 2: {parts[1][:100]}...")
                    print(f"  Label: {parts[2]}")
                else:
                    print(f"Sample {i+1}: {line.strip()[:200]}")
    except UnicodeDecodeError:
        print("File is binary, cannot read as text")

def explore_sentence_pack(file_path, num_samples=5):
    """Explore sentence_pack files with token embeddings"""
    print(f"\n{'='*80}")
    print(f"Exploring: {file_path}")
    print(f"{'='*80}")

    try:
        with open(file_path, 'rb') as f:
            samples_info = []
            sample_idx = 0
            seq_lengths = []

            # First pass: collect metadata and statistics
            while True:
                # Read number of tokens (int)
                num_tokens_bytes = f.read(4)
                if len(num_tokens_bytes) < 4:
                    break
                num_tokens = struct.unpack('i', num_tokens_bytes)[0]

                # Read embedding dimension (int)
                emb_dim_bytes = f.read(4)
                if len(emb_dim_bytes) < 4:
                    break
                emb_dim = struct.unpack('i', emb_dim_bytes)[0]

                # For first few samples, read embeddings to get statistics
                num_floats = num_tokens * emb_dim

                if sample_idx < num_samples and num_tokens < 10000:  # Avoid memory errors
                    embeddings_bytes = f.read(num_floats * 4)
                    if len(embeddings_bytes) < num_floats * 4:
                        break

                    embeddings = struct.unpack(f'{num_floats}f', embeddings_bytes)
                    embeddings_array = np.array(embeddings).reshape(num_tokens, emb_dim)

                    samples_info.append({
                        'sample_idx': sample_idx + 1,
                        'num_tokens': num_tokens,
                        'emb_dim': emb_dim,
                        'embeddings_shape': embeddings_array.shape,
                        'embeddings_mean': embeddings_array.mean(),
                        'embeddings_std': embeddings_array.std(),
                        'embeddings_min': embeddings_array.min(),
                        'embeddings_max': embeddings_array.max()
                    })
                else:
                    # Skip embeddings for remaining samples
                    f.seek(num_floats * 4, 1)

                seq_lengths.append(num_tokens)
                sample_idx += 1

            total_samples = sample_idx
            seq_lengths = np.array(seq_lengths)

            print(f"Total samples: {total_samples}")
            print(f"\nSequence length statistics:")
            print(f"  Min: {seq_lengths.min()}")
            print(f"  Max: {seq_lengths.max()}")
            print(f"  Mean: {seq_lengths.mean():.2f}")
            print(f"  Median: {np.median(seq_lengths):.2f}")
            print(f"  Std: {seq_lengths.std():.2f}")

            print(f"\nFirst {len(samples_info)} samples details:")
            for info in samples_info:
                print(f"\nSample {info['sample_idx']}:")
                print(f"  Tokens: {info['num_tokens']}")
                print(f"  Embedding dim: {info['emb_dim']}")
                print(f"  Shape: {info['embeddings_shape']}")
                print(f"  Statistics: mean={info['embeddings_mean']:.4f}, "
                      f"std={info['embeddings_std']:.4f}, "
                      f"min={info['embeddings_min']:.4f}, "
                      f"max={info['embeddings_max']:.4f}")

            return total_samples, samples_info

    except Exception as e:
        print(f"Error reading file: {e}")
        import traceback
        traceback.print_exc()
        return None, None

def explore_labels(file_path):
    """Explore label_pack.dat file"""
    print(f"\n{'='*80}")
    print(f"Exploring: {file_path}")
    print(f"{'='*80}")

    try:
        with open(file_path, 'rb') as f:
            labels = []
            while True:
                label_bytes = f.read(4)
                if len(label_bytes) < 4:
                    break
                # Try both int and float interpretation
                label_int = struct.unpack('i', label_bytes)[0]
                label_float = struct.unpack('f', label_bytes)[0]
                # Use int if it's in expected range (0-5)
                if 0 <= label_int <= 5:
                    labels.append(label_int)
                else:
                    labels.append(label_float)

        labels = np.array(labels)
        print(f"Total labels: {len(labels)}")
        print(f"\nLabel statistics:")
        print(f"  Min: {labels.min()}")
        print(f"  Max: {labels.max()}")
        print(f"  Mean: {labels.mean():.4f}")
        print(f"  Std: {labels.std():.4f}")
        print(f"\nLabel distribution:")
        unique, counts = np.unique(labels, return_counts=True)
        for val, count in zip(unique, counts):
            print(f"  Label {val}: {count} samples ({count/len(labels)*100:.2f}%)")

        print(f"\nFirst 20 labels: {labels[:20]}")

        return labels

    except Exception as e:
        print(f"Error reading file: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    data_dir = "data"

    # Explore formal dataset
    explore_formal_dataset(f"{data_dir}/TechArena_FormalDataset_EN_TRAIN.dat", num_samples=10)

    # Explore sentence pack 1
    total_1, _ = explore_sentence_pack(f"{data_dir}/sentence_pack_1.dat", num_samples=10)

    # Explore sentence pack 2
    total_2, _ = explore_sentence_pack(f"{data_dir}/sentence_pack_2.dat", num_samples=10)

    # Explore labels
    labels = explore_labels(f"{data_dir}/label_pack.dat")

    # Summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"Sentence pack 1 samples: {total_1}")
    print(f"Sentence pack 2 samples: {total_2}")
    print(f"Label samples: {len(labels) if labels is not None else 'N/A'}")
    print(f"Data consistency check: ", end="")
    if total_1 == total_2 == len(labels):
        print(f"PASSED (all {total_1} samples)")
    else:
        print(f"FAILED (pack1={total_1}, pack2={total_2}, labels={len(labels)})")
