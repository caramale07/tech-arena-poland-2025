"""
Improved Sentence Embedding Model for TechArena Poland 2025
Focus on better quality while maintaining good speed
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ImprovedSentenceEmbedding(nn.Module):
    """
    Improved model with better pooling and projection
    Targets higher quality score while keeping good speed
    """

    def __init__(self, input_size=768, output_size=256, hidden_size=384):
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


class ImprovedSentenceEmbeddingV2(nn.Module):
    """
    Alternative improved model with different architecture
    Uses weighted pooling and better normalization
    """

    def __init__(self, input_size=768, output_size=256):
        super().__init__()

        self.input_size = input_size
        self.output_size = output_size

        # Multi-head attention pooling (lightweight version)
        self.num_heads = 4
        self.head_dim = 32

        self.query = nn.Linear(input_size, self.num_heads * self.head_dim)
        self.key = nn.Linear(input_size, self.num_heads * self.head_dim)

        # Projection layers
        pooled_size = input_size * 2 + self.num_heads * self.head_dim

        self.projection = nn.Sequential(
            nn.Linear(pooled_size, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, output_size),
            nn.LayerNorm(output_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, emb_dim = x.shape

        # 1. Mean pooling
        mean_pool = torch.mean(x, dim=1)

        # 2. Max pooling
        max_pool, _ = torch.max(x, dim=1)

        # 3. Multi-head attention pooling
        Q = self.query(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        K = self.key(x).view(batch_size, seq_len, self.num_heads, self.head_dim)

        # Compute attention scores
        scores = torch.einsum('bqhd,bkhd->bhqk', Q, K) / (self.head_dim ** 0.5)
        attn_weights = F.softmax(scores.mean(dim=1), dim=-1)  # (batch, num_heads, seq_len)

        # Apply attention
        x_expanded = x.unsqueeze(1).expand(-1, self.num_heads, -1, -1)
        attn_output = torch.einsum('bhs,bhsd->bhd', attn_weights, x_expanded)
        attn_pool = attn_output.reshape(batch_size, -1)  # (batch, num_heads * head_dim)

        # Combine pooling strategies
        combined = torch.cat([mean_pool, max_pool, attn_pool], dim=-1)

        # Project
        output = self.projection(combined)

        return output


def get_model():
    """
    Factory function required by the competition platform.
    """
    model = ImprovedSentenceEmbedding(
        input_size=768,
        output_size=256,  # Increased from 128 for more expressiveness
        hidden_size=384
    )
    return model


if __name__ == "__main__":
    # Test the model
    print("Testing improved model...")

    model = get_model()
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test inference
    x = torch.randn(4, 10, 768)
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")

    # Speed test
    import time
    model.eval()
    x_large = torch.randn(32, 20, 768)

    with torch.no_grad():
        start = time.time()
        for _ in range(100):
            _ = model(x_large)
        elapsed = time.time() - start

    print(f"Speed: {elapsed / 100 * 1000:.3f} ms per batch (32 samples)")
    print("Model test passed!")
