"""
Analyze the binary format of the data files
"""
import struct
import numpy as np

# Check if files are numpy or torch format
def check_file_format(file_path):
    print(f"\n{'='*80}")
    print(f"Analyzing: {file_path}")
    print(f"{'='*80}")

    with open(file_path, 'rb') as f:
        # Check numpy magic number
        header = f.read(10)
        print(f"First 10 bytes (hex): {header.hex()}")
        print(f"First 10 bytes (ascii): {header}")

        # Check for numpy format
        if header[:6] == b'\x93NUMPY':
            print("Format: NumPy array")
            f.seek(0)
            try:
                data = np.load(f, allow_pickle=True)
                print(f"Shape: {data.shape if hasattr(data, 'shape') else 'N/A'}")
                print(f"Dtype: {data.dtype if hasattr(data, 'dtype') else 'N/A'}")
                if hasattr(data, 'shape') and len(data.shape) > 0:
                    print(f"First few elements: {data[:5] if len(data) > 5 else data}")
                return data
            except Exception as e:
                print(f"Error loading numpy: {e}")

        # Check for PyTorch format
        elif header[:4] == b'PK\x03\x04':
            print("Format: ZIP archive (likely PyTorch)")
            try:
                import torch
                f.seek(0)
                data = torch.load(f, map_location='cpu')
                print(f"Type: {type(data)}")
                if hasattr(data, 'shape'):
                    print(f"Shape: {data.shape}")
                    print(f"Dtype: {data.dtype}")
                return data
            except Exception as e:
                print(f"Error loading torch: {e}")

        else:
            print("Format: Custom binary")
            f.seek(0)
            # Try reading as structured binary
            first_vals = struct.unpack('10i', f.read(40))
            print(f"First 10 values as int32: {first_vals}")

            f.seek(0)
            first_floats = struct.unpack('10f', f.read(40))
            print(f"First 10 values as float32: {first_floats}")

    return None

# Analyze all files
check_file_format("data/sentence_pack_1.dat")
check_file_format("data/sentence_pack_2.dat")
check_file_format("data/label_pack.dat")
