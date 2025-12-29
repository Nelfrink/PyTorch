import torch

def test_gpu():
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU device: {torch.cuda.get_device_name(0)}")
        
        # Create a tensor and move it to GPU
        x = torch.rand(5, 3)
        print("\nRandom tensor on CPU:")
        print(x)
        
        x = x.cuda()
        print("\nTensor moved to GPU:")
        print(x)
        
        print("\nGPU test successful!")
    else:
        print("\nGPU not found. Please check your NVIDIA drivers and NVIDIA Container Toolkit installation.")

if __name__ == "__main__":
    test_gpu()
