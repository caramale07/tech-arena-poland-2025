"""
Submission Model for TechArena Poland 2025
This file will be submitted as part of the solution
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionPooling(nn.Module):
    """Attention-based pooling mechanism"""

    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x, lengths=None):
        """
        Args:
            x: (batch, seq_len, input_dim)
            lengths: (batch,) - actual sequence lengths (optional)

        Returns:
            (batch, input_dim)
        """
        # Compute attention scores
        attn_scores = self.attention(x)  # (batch, seq_len, 1)

        # Mask padding if lengths provided
        if lengths is not None:
            batch_size, seq_len = x.shape[0], x.shape[1]
            mask = torch.arange(seq_len, device=x.device).expand(batch_size, seq_len)
            mask = mask < lengths.unsqueeze(1)  # (batch, seq_len)
            attn_scores = attn_scores.squeeze(-1).masked_fill(~mask, float('-inf'))
            attn_scores = attn_scores.unsqueeze(-1)

        # Apply softmax
        attn_weights = F.softmax(attn_scores, dim=1)  # (batch, seq_len, 1)

        # Weighted sum
        output = torch.sum(attn_weights * x, dim=1)  # (batch, input_dim)

        return output


class LightweightSentenceEmbedding(nn.Module):
    """
    Lightweight model for sentence embedding using multiple pooling strategies
    """

    def __init__(self, input_size=768, output_size=128, hidden_size=256):
        super().__init__()

        self.input_size = input_size
        self.output_size = output_size

        # Attention pooling for learnable weighted aggregation
        self.attention_pool = AttentionPooling(input_size, hidden_dim=128)

        # Projection layers
        # We'll combine mean, max, and attention pooling (3 * input_size)
        combined_size = input_size * 3

        self.projection = nn.Sequential(
            nn.Linear(combined_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, 768) - token embeddings

        Returns:
            (batch, output_size) - sentence embeddings
        """
        batch_size, seq_len, emb_dim = x.shape

        # 1. Mean pooling
        mean_pool = torch.mean(x, dim=1)  # (batch, emb_dim)

        # 2. Max pooling
        max_pool, _ = torch.max(x, dim=1)  # (batch, emb_dim)

        # 3. Attention pooling
        attn_pool = self.attention_pool(x, lengths=None)  # (batch, emb_dim)

        # Combine all pooling strategies
        combined = torch.cat([mean_pool, max_pool, attn_pool], dim=-1)  # (batch, 3*emb_dim)

        # Project to output dimension
        output = self.projection(combined)  # (batch, output_size)

        return output


def get_model():
    """
    Factory function required by the competition platform.
    Returns the model instance.
    Weights will be loaded automatically by the platform.
    """
    model = LightweightSentenceEmbedding(
        input_size=768,
        output_size=128,
        hidden_size=256
    )
    return model


if __name__ == "__main__":
    # Test the submission model
    print("Testing submission model...")

    model = get_model()
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test with sample input
    batch_size = 4
    seq_len = 10
    x = torch.randn(batch_size, seq_len, 768)

    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print("Model test passed!")
