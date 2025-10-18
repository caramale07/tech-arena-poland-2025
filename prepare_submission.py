"""
Prepare submission package for TechArena Poland 2025
Creates a zip file with model.py and model.bin
"""

import argparse
import shutil
import os
import zipfile


def prepare_submission(model_py_path, model_bin_path, output_name="submission"):
    """
    Prepare submission package

    Args:
        model_py_path: Path to Python file with get_model() function
        model_bin_path: Path to model weights (.bin file)
        output_name: Base name for output files (without extension)
    """
    # Ensure both files exist
    if not os.path.exists(model_py_path):
        raise FileNotFoundError(f"Model Python file not found: {model_py_path}")
    if not os.path.exists(model_bin_path):
        raise FileNotFoundError(f"Model weights file not found: {model_bin_path}")

    # Create temporary directory for submission files
    temp_dir = "temp_submission"
    os.makedirs(temp_dir, exist_ok=True)

    try:
        # Copy files to temp directory with correct naming
        # Both files must have the same base name
        target_py = os.path.join(temp_dir, f"{output_name}.py")
        target_bin = os.path.join(temp_dir, f"{output_name}.bin")

        shutil.copy(model_py_path, target_py)
        shutil.copy(model_bin_path, target_bin)

        print(f"Copied {model_py_path} -> {target_py}")
        print(f"Copied {model_bin_path} -> {target_bin}")

        # Create zip file
        zip_path = f"{output_name}.zip"
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            zipf.write(target_py, f"{output_name}.py")
            zipf.write(target_bin, f"{output_name}.bin")

        print(f"\nSubmission package created: {zip_path}")

        # Show file sizes
        py_size = os.path.getsize(target_py)
        bin_size = os.path.getsize(target_bin)
        zip_size = os.path.getsize(zip_path)

        print(f"\nFile sizes:")
        print(f"  {output_name}.py:  {py_size:,} bytes ({py_size / 1024:.2f} KB)")
        print(f"  {output_name}.bin: {bin_size:,} bytes ({bin_size / 1024:.2f} KB)")
        print(f"  {output_name}.zip: {zip_size:,} bytes ({zip_size / 1024:.2f} KB)")

        # Verify the submission
        print(f"\nVerifying submission...")
        verify_submission(zip_path, output_name)

    finally:
        # Clean up temp directory
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)


def verify_submission(zip_path, base_name):
    """Verify the submission package"""
    import torch

    with zipfile.ZipFile(zip_path, 'r') as zipf:
        files = zipf.namelist()
        print(f"Files in zip: {files}")

        # Check required files
        required_files = [f"{base_name}.py", f"{base_name}.bin"]
        for req_file in required_files:
            if req_file not in files:
                print(f"ERROR: Missing required file: {req_file}")
                return False

    # Extract and test the model
    extract_dir = "temp_verify"
    os.makedirs(extract_dir, exist_ok=True)

    try:
        with zipfile.ZipFile(zip_path, 'r') as zipf:
            zipf.extractall(extract_dir)

        # Import the model
        import sys
        sys.path.insert(0, extract_dir)

        # Import and test
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "submission_module",
            os.path.join(extract_dir, f"{base_name}.py")
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        # Get model
        model = module.get_model()
        print(f"Model class: {model.__class__.__name__}")
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

        # Load weights
        weights_path = os.path.join(extract_dir, f"{base_name}.bin")
        state_dict = torch.load(weights_path, map_location='cpu')
        model.load_state_dict(state_dict)
        print("Weights loaded successfully")

        # Test inference
        model.eval()
        with torch.no_grad():
            test_input = torch.randn(4, 10, 768)
            output = model(test_input)
            print(f"Test inference: {test_input.shape} -> {output.shape}")

        print("\nVerification PASSED!")
        return True

    except Exception as e:
        print(f"\nVerification FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

    finally:
        # Clean up
        if os.path.exists(extract_dir):
            shutil.rmtree(extract_dir)
        # Remove temp path from sys.path
        if extract_dir in sys.path:
            sys.path.remove(extract_dir)


def main():
    parser = argparse.ArgumentParser(description="Prepare submission package")
    parser.add_argument('--model_py', type=str, required=True,
                        help='Path to Python file with get_model() function')
    parser.add_argument('--model_bin', type=str, required=True,
                        help='Path to model weights (.bin file)')
    parser.add_argument('--output_name', type=str, default='submission',
                        help='Base name for output files (default: submission)')
    args = parser.parse_args()

    prepare_submission(args.model_py, args.model_bin, args.output_name)


if __name__ == "__main__":
    main()
