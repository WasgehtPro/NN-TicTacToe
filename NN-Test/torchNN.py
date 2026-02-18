import torch

# 1 input, 1 output
D_in = 1
D_out = 1
N = 10

# lineare schicht
lineare_schicht = torch.nn.Linear(in_features=D_in, out_features=D_out)
gelu = torch.nn.GELU()
softmax = torch.nn.Softmax(dim = -1)
norm = torch.nn.LayerNorm(normalized_shape=3) # bringt werte näher aneinander (ca 1 abstand) -> verhindert zu hohe / kleine werte
dropout = torch.nn.Dropout(p=0.5) # funktioniert NUR während training. Setzt Inputs Zufällig auf 0% / 200% wenn p=0.5 etc.

# wahre werte
w = torch.tensor([[2.]])
b = torch.tensor(1)
x = torch.randn(N, D_in)

# erstellte parameter ausgeben
print(f"Layer Weight (W): {lineare_schicht.weight}")
print(f"Layer Bias (B): {lineare_schicht.bias}")

y_pred_nn = lineare_schicht(x)

print(f"Erste 3 Predictions / Output von lineare_schicht(x) \n: {y_pred_nn[:3]}")
print(f"Gelu output \n: {gelu(lineare_schicht(x))[:3]}")
print(softmax(torch.tensor([1., 4., 3.])))
print(norm(torch.tensor([1., 4., 3.])))
print(dropout(torch.ones(1, 10))) # +- 50%