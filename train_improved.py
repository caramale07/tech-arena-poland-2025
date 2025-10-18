"""
Improved Training Script with Better Loss Functions
Focus on maximizing quality score
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import numpy as np
from tqdm import tqdm
import argparse

from data_loader import SentenceEmbeddingDataset, collate_fn
from model_improved import ImprovedSentenceEmbedding


class ImprovedLoss(nn.Module):
    """
    Improved loss function optimized for similarity prediction
    """

    def __init__(self):
        super().__init__()

    def forward(self, emb1, emb2, labels):
        """
        Args:
            emb1, emb2: (batch, emb_dim)
            labels: (batch,) - similarity scores 0-5

        Returns:
            loss: scalar
        """
        # Normalize embeddings for better cosine similarity
        emb1_norm = F.normalize(emb1, p=2, dim=1)
        emb2_norm = F.normalize(emb2, p=2, dim=1)

        # Cosine similarity
        cos_sim = torch.sum(emb1_norm * emb2_norm, dim=1)  # [-1, 1]

        # Convert to [0, 1] range
        cos_sim_scaled = (cos_sim + 1.0) / 2.0  # [0, 1]

        # Normalize labels to [0, 1]
        normalized_labels = labels.float() / 5.0

        # MSE loss on scaled cosine similarity
        cos_loss = F.mse_loss(cos_sim_scaled, normalized_labels)

        # Additional loss: Euclidean distance
        l2_dist = torch.norm(emb1_norm - emb2_norm, p=2, dim=1)
        # Convert distance to similarity (0 = same, sqrt(2) = opposite)
        dist_similarity = 1.0 - (l2_dist / 1.414).clamp(0, 1)
        dist_loss = F.mse_loss(dist_similarity, normalized_labels)

        # Combine losses
        total_loss = 0.8 * cos_loss + 0.2 * dist_loss

        return total_loss


def compute_metrics(emb1, emb2, labels):
    """Compute evaluation metrics"""
    # Normalize embeddings
    emb1_norm = F.normalize(emb1, p=2, dim=1)
    emb2_norm = F.normalize(emb2, p=2, dim=1)

    # Cosine similarity
    cos_sim = torch.sum(emb1_norm * emb2_norm, dim=1)

    # Convert to 0-5 scale
    predicted_scores = ((cos_sim + 1.0) / 2.0 * 5.0).clamp(0, 5)

    # Metrics
    mse = F.mse_loss(predicted_scores, labels.float())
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
        'pearson': pearson.item()
    }


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    all_emb1, all_emb2, all_labels = [], [], []

    for emb1, emb2, labels, len1, len2 in tqdm(dataloader, desc="Training"):
        emb1, emb2, labels = emb1.to(device), emb2.to(device), labels.to(device)

        optimizer.zero_grad()

        # Forward pass
        sent_emb1 = model(emb1)
        sent_emb2 = model(emb2)

        # Compute loss
        loss = criterion(sent_emb1, sent_emb2, labels)

        # Backward pass
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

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

            # Forward pass
            sent_emb1 = model(emb1)
            sent_emb2 = model(emb2)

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
    parser.add_argument('--output_size', type=int, default=256)
    parser.add_argument('--hidden_size', type=int, default=384)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=0.0005)
    parser.add_argument('--val_split', type=float, default=0.15)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save_path', type=str, default='improved_model.bin')
    args = parser.parse_args()

    # Set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device('cpu')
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
        num_workers=0
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )

    # Create model
    print(f"\nCreating improved model with output_size={args.output_size}")
    model = ImprovedSentenceEmbedding(
        input_size=768,
        output_size=args.output_size,
        hidden_size=args.hidden_size
    )
    model = model.to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    # Loss and optimizer
    criterion = ImprovedLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )

    # Training loop
    best_val_mse = float('inf')
    patience_counter = 0
    patience = 15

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
        scheduler.step()
        print(f"Learning rate: {optimizer.param_groups[0]['lr']:.6f}")

        # Save best model based on MSE (competition metric)
        if val_metrics['mse'] < best_val_mse:
            best_val_mse = val_metrics['mse']
            torch.save(model.state_dict(), args.save_path)
            print(f"Saved best model to {args.save_path} (MSE: {best_val_mse:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= patience:
            print(f"\nEarly stopping after {epoch + 1} epochs")
            break

    print(f"\n{'='*80}")
    print("Training completed!")
    print(f"Best validation MSE: {best_val_mse:.4f}")
    print(f"Model saved to: {args.save_path}")


if __name__ == "__main__":
    main()
