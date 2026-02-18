import torch

# tensor als normale variable
x = torch.tensor([1, 2, 3])

# tensor als lernende variable
# speichert jede operation, welche auf diesem tensor ausgeführt wird
# -> datentyp muss float sein
y = torch.tensor([[1.0], [2.0, 3.0]], requires_grad=True)

print(f"Autograd von x: {x.requires_grad}")
print(f"Autograd von y: {y.requires_grad}")