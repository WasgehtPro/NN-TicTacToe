import torch
import torch.nn as nn
import torch.optim as optim

# von nn.Module erben
class nnModel(nn.Module):
    def __init__(self, in_features, out_features):  # Neuronenschichten definieren
        super().__init__()
        # lineare schicht als beispiel
        self.lineare_schicht = nn.Linear(in_features, out_features)

    def forward(self, x):
        # im forward pass werden alle schichten verbunden
        x = self.lineare_schicht(x)
        # x = self.andere_schicht(x) ...
        return x
    
# instanzieren
model = nnModel(in_features=1, out_features=1)
print("Model Architektur")
print(model)

# Hyperparameter
lern_rate, epochen = 0.01, 1000

# adam als verwendeter algorythmus hinter optimizer
# model.parameters() gibt auskunft über tensoren, welche verwaltet werden sollen
optimizer = optim.Adam(model.parameters(), lr=lern_rate)

# rechnet mse loss automatisch aus
loss_fn = nn.MSELoss()

# updaten:
# optimizer.zero_grad() um gradients zu löschen
# loss.backward() um neue zu generieren
# optimizer.step() um parameter auf basis der gradients anzupassen

true_w = torch.tensor([[2.0]])
true_b = torch.tensor(1.0)
x = torch.randn(10, 1)
y_true = x @ true_w + true_b + torch.randn(10, 1) * 0.1 # kleine abfälschung

for epoche in range(epochen):
    # forward pass
    y_pred = model(x)

    # loss berechnen
    loss = loss_fn(y_pred, y_true)

    # 3 schritte, um zu updaten
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoche % 10 == 0:
        print(f"Epoche: {epoche}: Loss: {loss.item()}")