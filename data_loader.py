"""
Data loader for TechArena Poland 2025 Sentence Embedding Challenge
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Tuple


class SentenceEmbeddingDataset(Dataset):
    """Dataset for sentence pair embeddings and similarity labels"""

    def __init__(self, pack1_path: str, pack2_path: str, label_path: str):
        """
        Args:
            pack1_path: Path to sentence_pack_1.dat (first sentence embeddings)
            pack2_path: Path to sentence_pack_2.dat (second sentence embeddings)
            label_path: Path to label_pack.dat (similarity labels 0-5)
        """
        self.embeddings1 = self._load_sentence_pack(pack1_path)
        self.embeddings2 = self._load_sentence_pack(pack2_path)
        self.labels = self._load_labels(label_path)

        assert len(self.embeddings1) == len(self.embeddings2) == len(self.labels), \
            f"Data mismatch: {len(self.embeddings1)} vs {len(self.embeddings2)} vs {len(self.labels)}"

        print(f"Loaded dataset with {len(self)} samples")
        print(f"Sequence length stats: min={min(len(e) for e in self.embeddings1)}, "
              f"max={max(len(e) for e in self.embeddings1)}, "
              f"mean={np.mean([len(e) for e in self.embeddings1]):.2f}")

    def _load_sentence_pack(self, file_path: str) -> List[np.ndarray]:
        """Load sentence embeddings from .dat file (text format)"""
        embeddings = []

        with open(file_path, 'r') as f:
            for line_num, line in enumerate(f):
                parts = line.strip().split()
                if len(parts) < 2:
                    continue

                num_tokens = int(parts[0])
                emb_dim = int(parts[1])

                # Read embedding values (rest of the line)
                values = [float(x) for x in parts[2:]]

                if len(values) != num_tokens * emb_dim:
                    print(f"Warning: Line {line_num} has {len(values)} values, "
                          f"expected {num_tokens * emb_dim}")
                    continue

                # Reshape to (num_tokens, emb_dim)
                embedding = np.array(values, dtype=np.float32).reshape(num_tokens, emb_dim)
                embeddings.append(embedding)

                if (line_num + 1) % 1000 == 0:
                    print(f"Loaded {line_num + 1} samples from {file_path}")

        return embeddings

    def _load_labels(self, file_path: str) -> np.ndarray:
        """Load similarity labels from .dat file (text format, 0-5 scale)"""
        labels = []

        with open(file_path, 'r') as f:
            for line in f:
                label = int(line.strip())
                labels.append(label)

        return np.array(labels, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            emb1: First sentence embedding (seq_len1, 768)
            emb2: Second sentence embedding (seq_len2, 768)
            label: Similarity label (0-5)
        """
        emb1 = torch.from_numpy(self.embeddings1[idx])
        emb2 = torch.from_numpy(self.embeddings2[idx])
        label = torch.tensor(self.labels[idx], dtype=torch.long)

        return emb1, emb2, label


def collate_fn(batch):
    """
    Custom collate function to handle variable-length sequences.
    Pads sequences to max length in batch.

    Args:
        batch: List of (emb1, emb2, label) tuples

    Returns:
        emb1_padded: (batch_size, max_seq_len1, 768)
        emb2_padded: (batch_size, max_seq_len2, 768)
        labels: (batch_size,)
        lengths1: (batch_size,) - original sequence lengths
        lengths2: (batch_size,) - original sequence lengths
    """
    emb1_list, emb2_list, labels = zip(*batch)

    # Get max lengths
    max_len1 = max(e.shape[0] for e in emb1_list)
    max_len2 = max(e.shape[0] for e in emb2_list)

    # Pad sequences
    emb1_padded = []
    emb2_padded = []
    lengths1 = []
    lengths2 = []

    for emb1, emb2 in zip(emb1_list, emb2_list):
        len1, len2 = emb1.shape[0], emb2.shape[0]
        lengths1.append(len1)
        lengths2.append(len2)

        # Pad with zeros
        if len1 < max_len1:
            pad = torch.zeros(max_len1 - len1, emb1.shape[1])
            emb1 = torch.cat([emb1, pad], dim=0)
        if len2 < max_len2:
            pad = torch.zeros(max_len2 - len2, emb2.shape[1])
            emb2 = torch.cat([emb2, pad], dim=0)

        emb1_padded.append(emb1)
        emb2_padded.append(emb2)

    emb1_padded = torch.stack(emb1_padded)
    emb2_padded = torch.stack(emb2_padded)
    labels = torch.stack(labels)
    lengths1 = torch.tensor(lengths1)
    lengths2 = torch.tensor(lengths2)

    return emb1_padded, emb2_padded, labels, lengths1, lengths2


if __name__ == "__main__":
    # Test the data loader
    print("Testing data loader...")

    dataset = SentenceEmbeddingDataset(
        pack1_path="data/sentence_pack_1.dat",
        pack2_path="data/sentence_pack_2.dat",
        label_path="data/label_pack.dat"
    )

    print(f"\nDataset size: {len(dataset)}")

    # Test single sample
    emb1, emb2, label = dataset[0]
    print(f"\nSample 0:")
    print(f"  Embedding 1 shape: {emb1.shape}")
    print(f"  Embedding 2 shape: {emb2.shape}")
    print(f"  Label: {label}")

    # Test data loader
    loader = DataLoader(dataset, batch_size=4, shuffle=False, collate_fn=collate_fn)
    batch = next(iter(loader))
    emb1_batch, emb2_batch, labels_batch, len1, len2 = batch

    print(f"\nBatch test:")
    print(f"  Embedding 1 batch shape: {emb1_batch.shape}")
    print(f"  Embedding 2 batch shape: {emb2_batch.shape}")
    print(f"  Labels batch shape: {labels_batch.shape}")
    print(f"  Lengths 1: {len1}")
    print(f"  Lengths 2: {len2}")
    print(f"  Labels: {labels_batch}")

    # Check label distribution
    print(f"\nLabel distribution:")
    unique, counts = np.unique(dataset.labels, return_counts=True)
    for val, count in zip(unique, counts):
        print(f"  Label {val}: {count} samples ({count / len(dataset) * 100:.2f}%)")
