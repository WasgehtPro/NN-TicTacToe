import torch

# anzahl der reihen im tensor (anzahl der predictions pro durchlauf)
N = 10

# jeder punkt hat einen input und einen ouput
D_in = 1
D_out = 1

# x wert erstellen
#          10 reihen, 1 zeile
x = torch.randn(N, D_in)

# tatsächlichen zielwert erstellen
true_W = torch.tensor([[2.0]])
true_b = torch.tensor(1.0)

# y = x @ W + b als formel für lineare schicht eines neurons
y_true = x @ true_W + true_b + torch.randn(N, D_out) * 0.1 # kleine abfälschung
print(f"y_true: {y_true}")

# parameter mit zufallswerten, welche wir so nah wie möglich an die wahren parameter anpassen wollen
# Shapes müssen für matrixmultiplikation (@) passen
w = torch.randn(D_in, D_out, requires_grad=True)
b = torch.randn(1, requires_grad=True)

# forward pass
y_pred = x @ w + b
print(f"y_pred: {y_pred}")

# loss berechnen (wie sehr waren wir falsch?)
# mean squared error formel
differenz = y_pred - y_true
quadrierte_Differenz = differenz ** 2 # um positiv zu machen
loss = quadrierte_Differenz.mean() # durchschnittliche fehlerquote
print(f"Loss: {loss ** 0.5}") # wurzel um wieder in originalgröße zu kommen (veranschaulichung)

# backward pass -> berechnet, wie wir w und b anpassen müssen, um den loss zu minimieren
# formel: Loss / w bzw Loss / b
loss.backward() # berechnet die gradients für w und b  und speichert sie in w.grad und b.grad
print(f"Gradient für w (L / W): {w.grad}")
print(f"Gradient für b (L / b): {b.grad}")
# w.grad < 0 -> loss wird minimiert, wenn w größer wird
# w.grad > 0 -> loss wird minimiert, wenn w kleiner wird

# Werte anpassen, aber wie?
# Gradient descent formel: w = w - learning_rate(z.b. 0.01) * w.grad(loss)
with torch.no_grad(): # damit wir nicht wieder gradients berechnen, wenn wir w und b anpassen
  learning_rate = 0.01
  w = w - learning_rate * w.grad
  b = b - learning_rate * b.grad

  #w.grad.zero_() # damit wir nicht die alten gradients behalten, welche wir schon angepasst haben
  #b.grad.zero_() # -> leere gradients für nächsten durchlauf