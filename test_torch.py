
import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA version used by PyTorch:", torch.version.cuda)

    # Create a tensor directly on the GPU
    x = torch.randn(3, 3, device="cuda")
    y = torch.randn(3, 3, device="cuda")

    result = torch.matmul(x, y)

    print("\nMatrix multiplication result:")
    print(result)

    print("\nGPU test successful!")
else:
    print("GPU not detected by PyTorch. We need to troubleshoot.")
