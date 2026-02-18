import torch
import torch.nn as nn
torch.autograd.set_detect_anomaly(True)

class Tic_Tac_Toe_Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.gelu = nn.GELU()

        self.eingangsschicht = nn.Linear(28, 32)
        self.verborgene_schicht = nn.Linear(32, 32)
        self.ausgangsschicht = nn.Linear(32, 9)

    def forward(self, x):
        x = self.eingangsschicht(x)
        x = self.gelu(self.verborgene_schicht(x))
        x = self.ausgangsschicht(x)

        return x

    def gib_besten_zug(self, feld, legale_zuege):
        # Konvertiere das Feld in das richtige Format für das Netzwerk
        einschaetzung = self(torch.tensor(feld, dtype=torch.float32))

        # Finde den Index des besten Zugs
        for i in range(len(einschaetzung)):
            if i not in legale_zuege:
                einschaetzung[i] = -float('inf')  # Ungültige Züge auf -inf setzen, damit sie nicht gewählt werden
        
        bester_zug = torch.argmax(einschaetzung).item()

        return bester_zug, einschaetzung