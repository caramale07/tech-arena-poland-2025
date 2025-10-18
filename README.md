# TechArena Poland 2025 - Lightweight Sentence Embedding Challenge

Solution for the Huawei TechArena Poland 2025 competition: developing a lightweight model to convert token-level embeddings into sentence-level embeddings for similarity measurement.

## Challenge Overview

- **Task**: Convert token embeddings `(batch, seq_len, 768)` to sentence embeddings `(batch, output_dim)`
- **Constraints**: Single CPU core, optimized for inference speed
- **Evaluation**:
  - Quality score: 0-80 points (similarity accuracy)
  - Speed score: 0-20 points (inference time)
  - Total: 0-100 points

## Dataset

- **Training samples**: 5,600 sentence pairs
- **Sequence lengths**: 3-68 tokens (mean: 12.63)
- **Similarity labels**: 0-5 scale
- **Embedding dimension**: 768 (fixed input)
- **Format**: Text-based .dat files

### Label Distribution
- Label 0: 700 samples (12.50%)
- Label 1: 812 samples (14.50%)
- Label 2: 938 samples (16.75%)
- Label 3: 1276 samples (22.79%)
- Label 4: 1325 samples (23.66%)
- Label 5: 549 samples (9.80%)

## Solution Approach

### Model Architectures

Two model variants are implemented:

#### 1. Lightweight Model (Recommended for Quality)
- **Architecture**: Multi-pooling strategy with attention
  - Mean pooling
  - Max pooling
  - Learnable attention pooling
  - Combined projection: 768×3 → 256 → 128
- **Parameters**: 721,537
- **Speed**: ~4 ms per batch (32 samples)
- **Use case**: Higher accuracy, slightly slower

#### 2. Efficient Model (Recommended for Speed)
- **Architecture**: Mean pooling + linear projection
  - Mean pooling: (batch, seq_len, 768) → (batch, 768)
  - Linear projection: 768 → 128
- **Parameters**: 98,432
- **Speed**: ~0.75 ms per batch (32 samples)
- **Use case**: Fastest inference, good accuracy

### Training Strategy

1. **Loss Function**: Combined loss (70% cosine + 30% L2 distance)
2. **Optimizer**: Adam (lr=0.001, weight_decay=1e-5)
3. **Scheduler**: ReduceLROnPlateau (factor=0.5, patience=5)
4. **Regularization**: Dropout (0.1), early stopping (patience=10)
5. **Train/Val split**: 85/15 (4760/840 samples)
6. **Batch size**: 64
7. **Epochs**: 30 (with early stopping)

## Project Structure

```
tech-arena-poland-2025/
├── data/
│   ├── TechArena_FormalDataset_EN_TRAIN.dat  # Sentence pairs + labels (text)
│   ├── sentence_pack_1.dat                    # Token embeddings (text)
│   ├── sentence_pack_2.dat                    # Token embeddings (text)
│   └── label_pack.dat                         # Similarity labels (text)
│
├── data_loader.py                 # Dataset and DataLoader implementation
├── model.py                       # Model architectures (both variants)
├── train.py                       # Training script
├── evaluate.py                    # Evaluation script
│
├── submission_model.py            # Lightweight model for submission
├── submission_model_efficient.py  # Efficient model for submission
├── prepare_submission.py          # Creates submission zip package
│
├── explore_data.py               # Data exploration script
├── analyze_format.py             # File format analyzer
└── README.md                     # This file
```

## Usage

### 1. Data Exploration

```bash
python explore_data.py
```

### 2. Training

Train lightweight model (better quality):
```bash
python train.py --model_type lightweight --output_size 128 --batch_size 64 --epochs 30 --lr 0.001 --save_path lightweight_model.bin
```

Train efficient model (faster inference):
```bash
python train.py --model_type efficient --output_size 128 --batch_size 64 --epochs 30 --lr 0.001 --save_path efficient_model.bin
```

### 3. Evaluation

Evaluate lightweight model:
```bash
python evaluate.py --model_py submission_model.py --model_bin lightweight_model.bin
```

Evaluate efficient model:
```bash
python evaluate.py --model_py submission_model_efficient.py --model_bin efficient_model.bin
```

### 4. Prepare Submission

For lightweight model:
```bash
python prepare_submission.py --model_py submission_model.py --model_bin lightweight_model.bin --output_name my_model
```

For efficient model:
```bash
python prepare_submission.py --model_py submission_model_efficient.py --model_bin efficient_model.bin --output_name my_model
```

This creates `my_model.zip` containing:
- `my_model.py` - Python file with `get_model()` function
- `my_model.bin` - Model weights

## Requirements

```
Python 3.12
torch==2.3.0
numpy
tqdm
```

## Model Selection Guide

### Choose Lightweight Model if:
- Quality score is more important than speed
- You want the best possible similarity predictions
- Slight speed penalty is acceptable

### Choose Efficient Model if:
- Speed is critical (targeting max 20 speed points)
- You need minimal memory footprint
- Good-enough accuracy is acceptable

## Performance Expectations

Based on validation set (840 samples):

### Lightweight Model
- **Validation Loss**: ~0.17-0.20
- **MSE**: ~4-5
- **MAE**: ~1.6-1.8
- **Pearson Correlation**: ~0.3-0.4
- **Speed**: 3-4 ms per batch (32 samples) on CPU

### Efficient Model
- **Validation Loss**: ~0.20-0.23
- **MSE**: ~5-6
- **MAE**: ~1.8-2.0
- **Pearson Correlation**: ~0.2-0.3
- **Speed**: 0.7-1.0 ms per batch (32 samples) on CPU

## Key Design Decisions

1. **Output Dimension (128)**: Balances expressiveness and speed
2. **Multi-pooling**: Captures different aspects of sequence information
3. **Combined Loss**: Optimizes for both cosine similarity and distance
4. **CPU Optimization**: Simple operations (no complex attention mechanisms in efficient variant)
5. **Minimal Dependencies**: Only PyTorch, NumPy, standard library

## Potential Improvements

1. **Ensemble**: Combine lightweight and efficient models
2. **Data Augmentation**: Generate synthetic pairs
3. **Hyperparameter Tuning**: Grid search for optimal settings
4. **Quantization**: INT8 quantization for even faster inference
5. **Larger Output Dimension**: Try 256 or 512 if memory allows

## Competition Submission

The submission package must contain:
1. Python file with `get_model()` function returning `torch.nn.Module`
2. Binary file (.bin) with model weights
3. Both files must have the same base name
4. Files must be zipped together

The platform will:
1. Call `get_model()` to instantiate the model
2. Load weights from the .bin file
3. Test with input shape `(batch, seq_len, 768)`
4. Expect output shape `(batch, output_dim)`

## Author

Solution for TechArena Poland 2025 by Huawei

## License

This code is provided for the competition and educational purposes.
