import torch

shape = (2, 3)
ones = torch.ones(shape)
zeros = torch.zeros(shape)
random = torch.randn(shape) # randn von -1 bis 1; rand von 0 bis 1

print("Random: ", random)
print(f"Durchschnitt: {random.mean()}")
print(f"Höchster Wert: {random.argmax()}")