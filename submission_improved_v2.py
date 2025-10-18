"""
Improved Submission Model V2 for TechArena Poland 2025
Optimized for maximum quality score with 384-dim output
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ImprovedSentenceEmbedding(nn.Module):
    """
    Improved model with better pooling and projection
    384-dimensional output for maximum expressiveness
    """

    def __init__(self, input_size=768, output_size=384, hidden_size=512):
        super().__init__()

        self.input_size = input_size
        self.output_size = output_size

        # Lightweight attention for pooling
        self.attention = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

        # Enhanced projection with residual connection
        # Combine mean + max + attention pooling
        combined_size = input_size * 3

        self.projection = nn.Sequential(
            nn.Linear(combined_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_size // 2, output_size)
        )

        # Layer normalization for output
        self.output_norm = nn.LayerNorm(output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, 768) - token embeddings

        Returns:
            (batch, output_size) - sentence embeddings
        """
        batch_size, seq_len, emb_dim = x.shape

        # 1. Mean pooling
        mean_pool = torch.mean(x, dim=1)  # (batch, 768)

        # 2. Max pooling
        max_pool, _ = torch.max(x, dim=1)  # (batch, 768)

        # 3. Attention pooling
        attn_scores = self.attention(x)  # (batch, seq_len, 1)
        attn_weights = F.softmax(attn_scores, dim=1)
        attn_pool = torch.sum(attn_weights * x, dim=1)  # (batch, 768)

        # Combine all pooling strategies
        combined = torch.cat([mean_pool, max_pool, attn_pool], dim=-1)  # (batch, 2304)

        # Project to output dimension
        output = self.projection(combined)  # (batch, output_size)

        # Normalize output
        output = self.output_norm(output)

        return output


def get_model():
    """
    Factory function required by the competition platform.
    """
    model = ImprovedSentenceEmbedding(
        input_size=768,
        output_size=384,
        hidden_size=512
    )
    return model
