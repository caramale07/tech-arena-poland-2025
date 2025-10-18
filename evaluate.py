"""
Evaluation script to test model performance and speed
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import time
import argparse
from tqdm import tqdm

from data_loader import SentenceEmbeddingDataset, collate_fn


def evaluate_model(model_py_path, model_bin_path, data_pack1, data_pack2, data_labels, batch_size=32):
    """
    Evaluate model on dataset

    Args:
        model_py_path: Path to model Python file
        model_bin_path: Path to model weights
        data_pack1: Path to sentence pack 1
        data_pack2: Path to sentence pack 2
        data_labels: Path to labels
        batch_size: Batch size for evaluation
    """
    # Load model
    import importlib.util
    import os

    spec = importlib.util.spec_from_file_location("model_module", model_py_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    model = module.get_model()
    state_dict = torch.load(model_bin_path, map_location='cpu')
    model.load_state_dict(state_dict)
    model.eval()

    print(f"Model loaded from {model_bin_path}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Load dataset
    print(f"\nLoading dataset...")
    dataset = SentenceEmbeddingDataset(data_pack1, data_pack2, data_labels)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )

    # Evaluate
    print(f"\nEvaluating on {len(dataset)} samples...")

    all_emb1, all_emb2, all_labels = [], [], []
    total_time = 0
    num_batches = 0

    with torch.no_grad():
        for emb1, emb2, labels, len1, len2 in tqdm(dataloader, desc="Evaluating"):
            # Time the inference
            start = time.time()

            sent_emb1 = model(emb1)
            sent_emb2 = model(emb2)

            elapsed = time.time() - start
            total_time += elapsed
            num_batches += 1

            all_emb1.append(sent_emb1)
            all_emb2.append(sent_emb2)
            all_labels.append(labels)

    # Concatenate results
    all_emb1 = torch.cat(all_emb1, dim=0)
    all_emb2 = torch.cat(all_emb2, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    # Compute metrics
    print(f"\n{'='*80}")
    print("PERFORMANCE METRICS")
    print(f"{'='*80}")

    # Cosine similarity
    cos_sim = F.cosine_similarity(all_emb1, all_emb2, dim=1)
    predicted_scores = (cos_sim * 5.0).clamp(0, 5)

    # MSE
    mse = F.mse_loss(predicted_scores, all_labels.float())
    print(f"MSE: {mse.item():.4f}")

    # MAE
    mae = torch.mean(torch.abs(predicted_scores - all_labels.float()))
    print(f"MAE: {mae.item():.4f}")

    # RMSE
    rmse = torch.sqrt(mse)
    print(f"RMSE: {rmse.item():.4f}")

    # Pearson correlation
    labels_mean = all_labels.float().mean()
    pred_mean = predicted_scores.mean()
    numerator = ((all_labels.float() - labels_mean) * (predicted_scores - pred_mean)).sum()
    denominator = torch.sqrt(
        ((all_labels.float() - labels_mean) ** 2).sum() *
        ((predicted_scores - pred_mean) ** 2).sum()
    )
    pearson = numerator / (denominator + 1e-8)
    print(f"Pearson Correlation: {pearson.item():.4f}")

    # Per-label accuracy (within ±0.5)
    correct_05 = (torch.abs(predicted_scores - all_labels.float()) <= 0.5).float().mean()
    print(f"Accuracy (±0.5): {correct_05.item() * 100:.2f}%")

    # Accuracy within ±1.0
    correct_10 = (torch.abs(predicted_scores - all_labels.float()) <= 1.0).float().mean()
    print(f"Accuracy (±1.0): {correct_10.item() * 100:.2f}%")

    # Speed metrics
    print(f"\n{'='*80}")
    print("SPEED METRICS")
    print(f"{'='*80}")

    avg_time_per_batch = total_time / num_batches
    avg_time_per_sample = total_time / len(dataset)

    print(f"Total inference time: {total_time:.4f} seconds")
    print(f"Average time per batch ({batch_size} samples): {avg_time_per_batch * 1000:.2f} ms")
    print(f"Average time per sample: {avg_time_per_sample * 1000:.4f} ms")
    print(f"Throughput: {len(dataset) / total_time:.2f} samples/second")

    # Distribution of predictions vs labels
    print(f"\n{'='*80}")
    print("PREDICTION DISTRIBUTION")
    print(f"{'='*80}")

    print("\nLabel distribution:")
    for label in range(6):
        count = (all_labels == label).sum().item()
        print(f"  Label {label}: {count} samples ({count / len(all_labels) * 100:.2f}%)")

    print("\nPredicted distribution (rounded):")
    predicted_rounded = predicted_scores.round().long()
    for label in range(6):
        count = (predicted_rounded == label).sum().item()
        print(f"  Predicted {label}: {count} samples ({count / len(predicted_rounded) * 100:.2f}%)")

    # Cosine similarity statistics
    print(f"\n{'='*80}")
    print("COSINE SIMILARITY STATISTICS")
    print(f"{'='*80}")
    print(f"Mean: {cos_sim.mean().item():.4f}")
    print(f"Std:  {cos_sim.std().item():.4f}")
    print(f"Min:  {cos_sim.min().item():.4f}")
    print(f"Max:  {cos_sim.max().item():.4f}")

    return {
        'mse': mse.item(),
        'mae': mae.item(),
        'rmse': rmse.item(),
        'pearson': pearson.item(),
        'accuracy_05': correct_05.item(),
        'accuracy_10': correct_10.item(),
        'avg_time_per_sample_ms': avg_time_per_sample * 1000,
        'throughput': len(dataset) / total_time
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_py', type=str, required=True,
                        help='Path to model Python file')
    parser.add_argument('--model_bin', type=str, required=True,
                        help='Path to model weights')
    parser.add_argument('--pack1', type=str, default='data/sentence_pack_1.dat',
                        help='Path to sentence pack 1')
    parser.add_argument('--pack2', type=str, default='data/sentence_pack_2.dat',
                        help='Path to sentence pack 2')
    parser.add_argument('--labels', type=str, default='data/label_pack.dat',
                        help='Path to labels')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for evaluation')
    args = parser.parse_args()

    evaluate_model(
        args.model_py,
        args.model_bin,
        args.pack1,
        args.pack2,
        args.labels,
        args.batch_size
    )


if __name__ == "__main__":
    main()
