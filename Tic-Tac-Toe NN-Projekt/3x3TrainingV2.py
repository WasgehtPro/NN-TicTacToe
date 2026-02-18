from ast import pattern
import torch
import torch.nn as nn
import torch.optim as optim
import os
from agent import Tic_Tac_Toe_Agent, device
from tictactoe import tictactoe
import random
import datetime

model_path = "tic_tac_toe_model_V2.pth"

# --- Agent erstellen ---
agent = Tic_Tac_Toe_Agent().to(device)

# --- Falls ein gespeichertes Modell existiert, laden ---
if os.path.exists(model_path):
    agent.load_state_dict(torch.load(model_path, map_location=device))
    print("Gespeichertes Modell geladen.")
else:
    print("Kein gespeichertes Modell gefunden. Neues Modell wird erstellt.")

loss_fn = nn.MSELoss()
optimizer = optim.Adam(agent.parameters(), lr=0.01)

# --- Initiale Parameter ---
CHANCE = 80.0  # Standardwert für zufällige Züge
REDUKTION = 0.995  # Standardwert für die Reduktion der Zufallschance pro Spiel

chance_input = input("Chance für zufälligen Zug (0-100) [Standard: " + str(CHANCE) + "]: ")
zufallsChance = float(chance_input) if chance_input else CHANCE

reduktion_input = input("Faktor um zufällige Chance pro Spiel zu reduzieren [Standard: " + str(REDUKTION) + "]: ")
zufallsReduktion = float(reduktion_input) if reduktion_input else REDUKTION

print(f"Zufallschance: {zufallsChance}, Reduktionsfaktor: {zufallsReduktion}")
print("---------------------------")

spiel_index = 1
spieler0Siege = 0
spielerXSiege = 0
unentschieden = 0
spiel = tictactoe(3, 3, 3)
siegesmuster = spiel.siegesmuster
print("Training läuft... (Strg+C zum Beenden)")
zyklus_start = datetime.datetime.now()

# Fortlaufendes Training
try:
    while True:
        # Spiel initialisieren
        spiel.leere_feld()
        spielerAmZug = 1  # Agent startet immer
        spiel_ergebnis = None

        while spiel_ergebnis is None:
            spielfeld = spiel.feld.copy()
            legale_zuege = spiel.gib_legale_zuege()

            if spielerAmZug == -1:
              spielzug, letzte_einschaetzungen = agent.gib_besten_zug(spielfeld, legale_zuege, zufallsChance)
              spiel.mache_zug(spielzug, spielerAmZug)
              spiel_ergebnis = spiel.pruefe_spielende()
              
              gewollte_einschaetzung = letzte_einschaetzungen.clone().detach()
              
              if spiel_ergebnis == spielerAmZug:
                  gewollte_einschaetzung[spielzug] += 1  # Belohnung für Sieg
              elif spiel_ergebnis == -spielerAmZug:
                  gewollte_einschaetzung[spielzug] -= 2  # Strafe für Niederlage
              elif spiel_ergebnis == 0:
                  gewollte_einschaetzung[spielzug] += 0.1  # Kleine Belohnung für Unentschieden
              
              if spiel_ergebnis != None:
                  optimizer.zero_grad()
                  loss = loss_fn(letzte_einschaetzungen, gewollte_einschaetzung)
                  loss.backward()
                  optimizer.step()
                  
            else:
              spielzug = random.choice(legale_zuege)
              spiel.mache_zug(spielzug, spielerAmZug)
              spiel_ergebnis = spiel.pruefe_spielende()

            spielerAmZug *= -1

        # Fortschritt anzeigen
        if spiel_index % 3000 == 0:
            print(f"Trainingsspiel {spiel_index} abgeschlossen. ZufallsChance: {zufallsChance:.2f}")
            print("Zeit seit letztem Zyklus: ", datetime.datetime.now() - zyklus_start)
            zyklus_start = datetime.datetime.now()
            torch.save(agent.state_dict(), model_path)
            print(f"Modell zwischengespeichert nach {spiel_index} Spielen.")
            print("Spieler 1 Siege: ", spielerXSiege)
            print("Spieler 0 Siege: ", spieler0Siege)
            print("Unentschieden: ", unentschieden)
            
        # Zufallschance reduzieren
        if zufallsChance > 5:
            zufallsChance *= zufallsReduktion
        else:
            zufallsChance = 5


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