import torch
import torch.nn as nn
import torch.optim as optim
import os
import datetime
from agentV2 import Tic_Tac_Toe_Agent as model
from tictactoe import tictactoe
import random

device = torch.device("cpu")
model_path = "tic_tac_toe_model_V3.pth"

# --- Agent erstellen ---
agent = model().to(device)

# --- Falls ein gespeichertes Modell existiert, laden ---
if os.path.exists(model_path):
    agent.load_state_dict(torch.load(model_path, map_location=device))
    print("Gespeichertes Modell geladen.")
else:
    print("Kein gespeichertes Modell gefunden. Neues Modell wird erstellt.")

loss_fn = nn.MSELoss()
optimizer = optim.Adam(agent.parameters(), lr=0.01)

# Hyperparameter
spiel_index = 1
spiel = tictactoe()
siegesmuster = spiel.siegesmuster
CHANCE = 100.0  # Standardwert für zufällige Züge
REDUKTION = 0.999  # Standardwert für die Reduktion der Zufallschance pro Spiel
MIN_CHANCE = 5.0  # Mindestchance für zufällige Züge

# Trainingsstatistiken
spieler0Siege = 0
spielerXSiege = 0
unentschieden = 0
zyklus_start = datetime.datetime.now()
zufallsChance = CHANCE

print("---------------------------")
print("Training läuft... (Strg+C zum Beenden)")

# Fortlaufendes Training
try:
    while True:
        # Spiel initialisieren
        spiel.leere_feld()
        spielerAmZug = 1  # Agent startet immer
        spiel_ergebnis = None

        while spiel_ergebnis is None:
            input = spiel.feld_zu_array(spiel.feld, spielerAmZug)
            legale_zuege = spiel.gib_legale_zuege()

            zug, einschaetzung = agent.gib_besten_zug(input, legale_zuege)
            if random.random() < zufallsChance:
                zug = random.choice(legale_zuege)

            spiel.mache_zug(zug, spielerAmZug)
            belohnung = None

            spiel_ergebnis = spiel.pruefe_spielende()
            if spiel_ergebnis == spielerAmZug:  # Agent hat gewonnen
                belohnung = torch.tensor([0.0] * 9, dtype=torch.float32)
                belohnung[zug] = 3.0  # Belohnung für den gewählten Zug

            elif spiel_ergebnis == 0:  # Unentschieden
                belohnung = torch.tensor([0.0] * 9, dtype=torch.float32)
                belohnung[zug] = 0.5  # Belohnung für den gewählten Zug

            if belohnung is not None:
                optimizer.zero_grad()
                loss = loss_fn(einschaetzung, belohnung)
                loss.backward()
                optimizer.step()

            spielerAmZug *= -1

        # Fortschritt anzeigen
        if spiel_index % 100 == 0:
            print(f"Trainingsspiel {spiel_index} abgeschlossen. ZufallsChance: {zufallsChance:.2f}")
            print("Zeit seit letztem Zyklus: ", datetime.datetime.now() - zyklus_start)
            zyklus_start = datetime.datetime.now()
            torch.save(agent.state_dict(), model_path)
            print(f"Modell zwischengespeichert nach {spiel_index} Spielen.")
            print("Spieler 1 Siege: ", spielerXSiege)
            print("Spieler 0 Siege: ", spieler0Siege)
            print("Unentschieden: ", unentschieden)
            
        # Zufallschance reduzieren
        if zufallsChance > MIN_CHANCE:
            zufallsChance *= REDUKTION
        else:
            zufallsChance = MIN_CHANCE


        # Siegstatistiken aktualisieren
        if spiel_ergebnis == 1:
            spielerXSiege += 1
        elif spiel_ergebnis == -1:
            spieler0Siege += 1
        elif spiel_ergebnis == 0:
            unentschieden += 1

        spiel_index += 1
        
except KeyboardInterrupt:
    print("\nTraining beendet durch Benutzer.")
    print("Spieler 1 Siege: ", spielerXSiege)
    print("Spieler 0 Siege: ", spieler0Siege)
    print("Unentschieden: ", unentschieden)

# --- Modell speichern ---
torch.save(agent.state_dict(), model_path)
print(f"Modell gespeichert unter '{model_path}'.")