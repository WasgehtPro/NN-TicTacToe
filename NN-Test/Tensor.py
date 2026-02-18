import torch

daten = [[1, 2, 3], [4, 5, 6]]
mein_tensor = torch.tensor(daten)

print(mein_tensor)

print(f"Shape: {mein_tensor.shape}")
print(f"Datatype: {mein_tensor.dtype}")
print(f"Device: {mein_tensor.device}")