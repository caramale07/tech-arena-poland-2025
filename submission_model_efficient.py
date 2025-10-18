"""
Efficient Submission Model for TechArena Poland 2025
Optimized for CPU inference speed
"""

import torch
import torch.nn as nn


class EfficientSentenceEmbedding(nn.Module):
    """
    Efficient model using mean pooling + lightweight projection
    Optimized for CPU inference speed
    """

    def __init__(self, input_size=768, output_size=128):
        super().__init__()

        self.input_size = input_size
        self.output_size = output_size

        # Simple projection: 768 -> output_size
        self.projection = nn.Sequential(
            nn.Linear(input_size, output_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, 768) - token embeddings

        Returns:
            (batch, output_size) - sentence embeddings
        """
        # Mean pooling (simple and fast)
        mean_pool = torch.mean(x, dim=1)  # (batch, 768)

        # Project to output dimension
        output = self.projection(mean_pool)  # (batch, output_size)

        return output


def get_model():
    """
    Factory function required by the competition platform.
    Returns the model instance.
    Weights will be loaded automatically by the platform.
    """
    model = EfficientSentenceEmbedding(
        input_size=768,
        output_size=128
    )
    return model


if __name__ == "__main__":
    # Test the submission model
    print("Testing efficient submission model...")

    model = get_model()
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test with sample input
    batch_size = 4
    seq_len = 10
    x = torch.randn(batch_size, seq_len, 768)

    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")

    # Speed test
    import time
    model.eval()
    x_large = torch.randn(32, 20, 768)

    with torch.no_grad():
        start = time.time()
        for _ in range(1000):
            _ = model(x_large)
        elapsed = time.time() - start

    print(f"Speed: {elapsed / 1000 * 1000:.3f} ms per batch (32 samples)")
    print("Model test passed!")
