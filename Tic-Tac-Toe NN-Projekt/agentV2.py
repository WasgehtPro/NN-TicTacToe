import torch
import torch.nn as nn
import random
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

    def gib_besten_zug(self, feld, legale_zuege, zufallsChance=0):
        """Gibt besten Zug zurück.

        zufallsChance: Prozent (0-100) Wahrscheinlichkeit, einen zufälligen legalen Zug zu wählen.
        """
        einschaetzung = self(torch.tensor(feld, dtype=torch.float32))

        # Optional zufälliger Zug
        if zufallsChance and random.randint(1, 100) <= int(zufallsChance):
            kachel = random.choice(legale_zuege)
            return kachel, einschaetzung

        # Erstelle Maske für legale Züge und benutze eine maskierte Version für argmax
        mask = torch.zeros_like(einschaetzung, dtype=torch.bool)
        if len(legale_zuege) > 0:
            mask[legale_zuege] = True
        neg_inf = torch.full_like(einschaetzung, -float('inf'))
        einschaetzung_fuer_argmax = torch.where(mask, einschaetzung, neg_inf)

        bester_zug = torch.argmax(einschaetzung_fuer_argmax).item()
        return bester_zug, einschaetzung