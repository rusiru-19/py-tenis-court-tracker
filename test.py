import torch
import cv2
import platform

print("CPU:", platform.processor())
print("PyTorch:", torch.__version__)
print("OpenCV:", cv2.__version__)

print("\nCUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("Compute capability:", torch.cuda.get_device_capability(0))
    print("CUDA version:", torch.version.cuda)

print("\nCPU threads:", torch.get_num_threads())