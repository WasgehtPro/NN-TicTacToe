import torch
import torch.nn as nn
import random

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # Geraet (GPU, falls möglich, sonst CPU) ermittlen -> wird als Parameter bei spaeteren Funktionen benoetigt

class Tic_Tac_Toe_Agent(nn.Module):  # !!! (nn.Module) gibt an, von welcher Klasse geerbt wird !!!
    def __init__(self):  # der Konstruktur gibt die neue Instanz aus, welche als "self" gespeichert wird
        super().__init__()  # super führt den Konstruktor der Elternklasse aus -> TTT_Agent erbt von "nn.Module"

        self.input_layer = nn.Linear(9, 32)  # wir erstellen die Variable als self."blablabla" damit diese im globalen Scope existieren und nicht wo anders deklarieren müssen, weil das schlechter aussieht x)
        self.hidden_layer = nn.Linear(32, 32)  # nn.Linear(x, y) erstellt x neuronen und verbindet sie mit y anderen. Die Verbindungen speichen dabei bspw. die einzelnen Gewichte
        self.output_layer = nn.Linear(32, 9)

    def forward(self, x):  # wird unter anderem ausgeführt bei self() und ist wichtig, weil voher noch andere logic laufen muss -> nicht self.forward(...) benutzen!
        x = torch.relu(self.input_layer(x))  # die Klasse "Linear" durchläuft die entsprechenden Neuronen auf Basis des eingegebenen "Tensors" (Array der auf GPU laufen kann) und gibt Ergebnis aus
        x = torch.relu(self.hidden_layer(x))  # torch.relu fixiert Ergebnis-Werte auf 0 - unendlich: relu ist wichtig, damit der Agent keine lineare Gleichung ist, da sonst "Gradients" (Verbesserungen) zu klein oder zu groß ausfallen
        x = self.output_layer(x)  # finaler Output ohne relu, um falsches verhalten zu bestrafen, da 0 neutral ist sowie um überhaupt negative output werde zu erhalten -> output auf Grundlage nicht linearem Tensor

        return x

    def gib_einschaetzung(self, feld):  # gibt tensor mit Q Wert (erwartete Belohnung?) fuer jeden Zug
        return self(torch.tensor(feld, dtype=torch.float32, device=device))

    def gib_besten_zug(self, feld, legale_zuege, zufallsChance=0):  # filtert ungueltige Zuege und gibt den als am besten bewerteten Zug
        feld_tensor = self.gib_einschaetzung(feld)
        einschaetzungen = self(feld_tensor)

        # ungueltige Zuege auf -inf setzen
        for i in range(len(einschaetzungen)):
            if i not in legale_zuege:
                einschaetzungen[i] = -float('inf')

        # zufaelliger Zug oder bester Zug
        if zufallsChance != 0 and random.randint(1, 100) <= zufallsChance:
            kachel = random.choice(legale_zuege)
        else:
            kachel = torch.argmax(einschaetzungen).item()

        return kachel, einschaetzungen
