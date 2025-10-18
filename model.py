"""
Lightweight Sentence Embedding Model for TechArena Poland 2025
Converts token-level embeddings (batch, seq_len, 768) to sentence embeddings (batch, output_dim)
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

    def __init__(self, input_size=768, output_size=256, hidden_size=256):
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

    def forward(self, x: torch.Tensor, lengths=None) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, 768) - token embeddings
            lengths: (batch,) - actual sequence lengths (optional)

        Returns:
            (batch, output_size) - sentence embeddings
        """
        batch_size, seq_len, emb_dim = x.shape

        # 1. Mean pooling (with length masking if provided)
        if lengths is not None:
            mask = torch.arange(seq_len, device=x.device).expand(batch_size, seq_len)
            mask = mask < lengths.unsqueeze(1)  # (batch, seq_len)
            masked_x = x * mask.unsqueeze(-1)  # (batch, seq_len, emb_dim)
            mean_pool = masked_x.sum(dim=1) / lengths.unsqueeze(-1).clamp(min=1)
        else:
            mean_pool = torch.mean(x, dim=1)  # (batch, emb_dim)

        # 2. Max pooling
        max_pool, _ = torch.max(x, dim=1)  # (batch, emb_dim)

        # 3. Attention pooling
        attn_pool = self.attention_pool(x, lengths)  # (batch, emb_dim)

        # Combine all pooling strategies
        combined = torch.cat([mean_pool, max_pool, attn_pool], dim=-1)  # (batch, 3*emb_dim)

        # Project to output dimension
        output = self.projection(combined)  # (batch, output_size)

        return output


class EfficientSentenceEmbedding(nn.Module):
    """
    More efficient model using only mean pooling + small projection
    Optimized for speed on CPU
    """

    def __init__(self, input_size=768, output_size=128):
        super().__init__()

        self.input_size = input_size
        self.output_size = output_size

        # Simple projection: 768 -> output_size
        self.projection = nn.Sequential(
            nn.Linear(input_size, output_size)
        )

    def forward(self, x: torch.Tensor, lengths=None) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, 768) - token embeddings
            lengths: (batch,) - actual sequence lengths (optional)

        Returns:
            (batch, output_size) - sentence embeddings
        """
        batch_size, seq_len, emb_dim = x.shape

        # Mean pooling with length masking if provided
        if lengths is not None:
            mask = torch.arange(seq_len, device=x.device).expand(batch_size, seq_len)
            mask = mask < lengths.unsqueeze(1)  # (batch, seq_len)
            masked_x = x * mask.unsqueeze(-1)  # (batch, seq_len, emb_dim)
            mean_pool = masked_x.sum(dim=1) / lengths.unsqueeze(-1).clamp(min=1)
        else:
            mean_pool = torch.mean(x, dim=1)  # (batch, emb_dim)

        # Project to output dimension
        output = self.projection(mean_pool)  # (batch, output_size)

        return output


def get_model(model_type="lightweight", output_size=128):
    """
    Factory function to create model

    Args:
        model_type: "lightweight" or "efficient"
        output_size: Output embedding dimension

    Returns:
        model: nn.Module
    """
    if model_type == "lightweight":
        return LightweightSentenceEmbedding(
            input_size=768,
            output_size=output_size,
            hidden_size=256
        )
    elif model_type == "efficient":
        return EfficientSentenceEmbedding(
            input_size=768,
            output_size=output_size
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")


if __name__ == "__main__":
    # Test the models
    print("Testing models...")

    # Create sample input
    batch_size = 4
    seq_len = 10
    input_dim = 768

    x = torch.randn(batch_size, seq_len, input_dim)
    lengths = torch.tensor([5, 10, 7, 8])

    # Test lightweight model
    print("\n--- Lightweight Model ---")
    model = get_model("lightweight", output_size=128)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    output = model(x, lengths)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")

    # Test efficient model
    print("\n--- Efficient Model ---")
    model_eff = get_model("efficient", output_size=128)
    print(f"Parameters: {sum(p.numel() for p in model_eff.parameters()):,}")

    output_eff = model_eff(x, lengths)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output_eff.shape}")

    # Test inference time
    import time

    print("\n--- Speed Test (CPU) ---")
    x = torch.randn(32, 20, 768)
    lengths = torch.randint(5, 20, (32,))

    # Lightweight model
    model.eval()
    with torch.no_grad():
        start = time.time()
        for _ in range(100):
            _ = model(x, lengths)
        elapsed = time.time() - start
    print(f"Lightweight: {elapsed / 100 * 1000:.2f} ms per batch (32 samples)")

    # Efficient model
    model_eff.eval()
    with torch.no_grad():
        start = time.time()
        for _ in range(100):
            _ = model_eff(x, lengths)
        elapsed = time.time() - start
    print(f"Efficient: {elapsed / 100 * 1000:.2f} ms per batch (32 samples)")
