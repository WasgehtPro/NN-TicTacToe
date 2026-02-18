import torch

data = [[1, 2, 3], [4, 5, 6]]
my_tensor = torch.tensor(data)

print(my_tensor)

print(f"Shape: {my_tensor.shape}")
print(f"Datatype: {my_tensor.dtype}")
print(f"Device: {my_tensor.device}")