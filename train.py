"""
Training script for TechArena Poland 2025 Sentence Embedding Challenge
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import numpy as np
from tqdm import tqdm
import argparse
import os

from data_loader import SentenceEmbeddingDataset, collate_fn
from model import get_model


class ContrastiveLoss(nn.Module):
    """Contrastive loss for sentence similarity"""

    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, emb1, emb2, labels):
        """
        Args:
            emb1: (batch, emb_dim)
            emb2: (batch, emb_dim)
            labels: (batch,) - similarity scores 0-5

        Returns:
            loss: scalar
        """
        # Cosine similarity
        cos_sim = F.cosine_similarity(emb1, emb2, dim=1)

        # Normalize labels to [0, 1]
        normalized_labels = labels.float() / 5.0

        # MSE loss between cosine similarity and normalized labels
        loss = F.mse_loss(cos_sim, normalized_labels)

        return loss


class CombinedLoss(nn.Module):
    """Combined loss: MSE on cosine similarity + L2 distance"""

    def __init__(self):
        super().__init__()

    def forward(self, emb1, emb2, labels):
        """
        Args:
            emb1: (batch, emb_dim)
            emb2: (batch, emb_dim)
            labels: (batch,) - similarity scores 0-5

        Returns:
            loss: scalar
        """
        # Normalize labels to [0, 1]
        normalized_labels = labels.float() / 5.0

        # Cosine similarity
        cos_sim = torch.cosine_similarity(emb1, emb2, dim=1)

        # L2 distance (normalized)
        l2_dist = torch.norm(emb1 - emb2, p=2, dim=1)
        max_dist = torch.sqrt(torch.tensor(emb1.shape[1] * 4.0))  # Approximate max distance
        normalized_dist = 1.0 - (l2_dist / max_dist).clamp(0, 1)

        # Combined loss: MSE on both similarities
        cos_loss = F.mse_loss(cos_sim, normalized_labels)
        dist_loss = F.mse_loss(normalized_dist, normalized_labels)

        loss = 0.7 * cos_loss + 0.3 * dist_loss

        return loss


def compute_metrics(emb1, emb2, labels):
    """
    Compute evaluation metrics

    Args:
        emb1: (N, emb_dim)
        emb2: (N, emb_dim)
        labels: (N,) - similarity scores 0-5

    Returns:
        metrics: dict
    """
    # Cosine similarity
    cos_sim = torch.cosine_similarity(emb1, emb2, dim=1)

    # Convert to 0-5 scale
    predicted_scores = (cos_sim * 5.0).clamp(0, 5)

    # MSE
    mse = F.mse_loss(predicted_scores, labels.float())

    # MAE
    mae = torch.mean(torch.abs(predicted_scores - labels.float()))

    # Pearson correlation
    labels_mean = labels.float().mean()
    pred_mean = predicted_scores.mean()
    numerator = ((labels.float() - labels_mean) * (predicted_scores - pred_mean)).sum()
    denominator = torch.sqrt(
        ((labels.float() - labels_mean) ** 2).sum() *
        ((predicted_scores - pred_mean) ** 2).sum()
    )
    pearson = numerator / (denominator + 1e-8)

    return {
        'mse': mse.item(),
        'mae': mae.item(),
        'pearson': pearson.item(),
        'cos_sim_mean': cos_sim.mean().item(),
        'cos_sim_std': cos_sim.std().item()
    }


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    all_emb1, all_emb2, all_labels = [], [], []

    for emb1, emb2, labels, len1, len2 in tqdm(dataloader, desc="Training"):
        emb1, emb2, labels = emb1.to(device), emb2.to(device), labels.to(device)
        len1, len2 = len1.to(device), len2.to(device)

        optimizer.zero_grad()

        # Forward pass
        sent_emb1 = model(emb1, len1)
        sent_emb2 = model(emb2, len2)

        # Compute loss
        loss = criterion(sent_emb1, sent_emb2, labels)

        # Backward pass
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        # Store for metrics
        all_emb1.append(sent_emb1.detach())
        all_emb2.append(sent_emb2.detach())
        all_labels.append(labels)

    # Compute metrics
    all_emb1 = torch.cat(all_emb1, dim=0)
    all_emb2 = torch.cat(all_emb2, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    metrics = compute_metrics(all_emb1, all_emb2, all_labels)

    return total_loss / len(dataloader), metrics


def validate(model, dataloader, criterion, device):
    """Validate the model"""
    model.eval()
    total_loss = 0
    all_emb1, all_emb2, all_labels = [], [], []

    with torch.no_grad():
        for emb1, emb2, labels, len1, len2 in tqdm(dataloader, desc="Validation"):
            emb1, emb2, labels = emb1.to(device), emb2.to(device), labels.to(device)
            len1, len2 = len1.to(device), len2.to(device)

            # Forward pass
            sent_emb1 = model(emb1, len1)
            sent_emb2 = model(emb2, len2)

            # Compute loss
            loss = criterion(sent_emb1, sent_emb2, labels)
            total_loss += loss.item()

            # Store for metrics
            all_emb1.append(sent_emb1)
            all_emb2.append(sent_emb2)
            all_labels.append(labels)

    # Compute metrics
    all_emb1 = torch.cat(all_emb1, dim=0)
    all_emb2 = torch.cat(all_emb2, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    metrics = compute_metrics(all_emb1, all_emb2, all_labels)

    return total_loss / len(dataloader), metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', type=str, default='lightweight', choices=['lightweight', 'efficient'])
    parser.add_argument('--output_size', type=int, default=128)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--val_split', type=float, default=0.15)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save_path', type=str, default='best_model.bin')
    args = parser.parse_args()

    # Set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Device
    device = torch.device('cpu')  # Competition requires CPU
    print(f"Using device: {device}")

    # Load dataset
    print("\nLoading dataset...")
    dataset = SentenceEmbeddingDataset(
        pack1_path="data/sentence_pack_1.dat",
        pack2_path="data/sentence_pack_2.dat",
        label_path="data/label_pack.dat"
    )

    # Split into train/val
    val_size = int(len(dataset) * args.val_split)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed)
    )

    print(f"Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0  # Single thread for consistency
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )

    # Create model
    print(f"\nCreating {args.model_type} model with output_size={args.output_size}")
    model = get_model(args.model_type, output_size=args.output_size)
    model = model.to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    # Loss and optimizer
    criterion = CombinedLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )

    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0
    patience = 10

    print("\nStarting training...")
    for epoch in range(args.epochs):
        print(f"\n{'='*80}")
        print(f"Epoch {epoch + 1}/{args.epochs}")
        print(f"{'='*80}")

        # Train
        train_loss, train_metrics = train_epoch(model, train_loader, criterion, optimizer, device)
        print(f"\nTrain Loss: {train_loss:.4f}")
        print(f"Train Metrics: MSE={train_metrics['mse']:.4f}, MAE={train_metrics['mae']:.4f}, "
              f"Pearson={train_metrics['pearson']:.4f}")

        # Validate
        val_loss, val_metrics = validate(model, val_loader, criterion, device)
        print(f"\nVal Loss: {val_loss:.4f}")
        print(f"Val Metrics: MSE={val_metrics['mse']:.4f}, MAE={val_metrics['mae']:.4f}, "
              f"Pearson={val_metrics['pearson']:.4f}")

        # Learning rate scheduling
        scheduler.step(val_loss)

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), args.save_path)
            print(f"Saved best model to {args.save_path}")
            patience_counter = 0
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= patience:
            print(f"\nEarly stopping after {epoch + 1} epochs")
            break

    print(f"\n{'='*80}")
    print("Training completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Model saved to: {args.save_path}")


if __name__ == "__main__":
    main()
