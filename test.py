import torch
print("CUDA:", torch.cuda.is_available())
print("Device count:", torch.cuda.device_count())
print("Torch CUDA version:", torch.version.cuda)