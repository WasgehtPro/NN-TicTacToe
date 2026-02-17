import torch
import os
from agent import Tic_Tac_Toe_Agent, device
from tictactoe import tictactoe

model_path = "tic_tac_toe_model_V2.pth"

# --- Load trained agent ---
agent = Tic_Tac_Toe_Agent().to(device)
if os.path.exists(model_path):
    agent.load_state_dict(torch.load(model_path, map_location=device))
    print("Gespeichertes Modell geladen.")
else:
    print("Kein gespeichertes Modell gefunden. Der Agent spielt zufällig.")

# --- Start Game ---
print("Willkommen zum Tic-Tac-Toe Demo!")
print("Du spielst als O (-1), Agent spielt als X (1).")

spiel = tictactoe(3, 3, 3)
siegesmuster = spiel.siegesmuster
spiel.leere_feld()

aktuellerSpieler = -1
spiel.zeige_feld()

def belohnung_fuer_block(spielfeld, kachel, spieler):
    # kachel als zug, welcher die KI nehmen will, aber noch NICHT genommen hat

    if spielfeld[kachel] != 0:
        return 0.0
    
    gegner = -spieler
    belohnung = 0.0

    for muster in siegesmuster:
        felder = [spielfeld[i] for i in muster]

        if kachel not in muster:
            if felder.count(gegner) == 2 and felder.count(spieler) == 0:
              belohnung -= 1.0  # Blockt keine drohende Linie

        else:
          if felder.count(gegner) == 2 and felder.count(spieler) == 0:
              belohnung += 1  # Blockt eine drohende Linie

    return belohnung

def macht_gewinnenden_zug(spielfeld, kachel, spieler):
    # kachel als zug, welcher die KI nehmen will, aber noch NICHT genommen hat

    if spielfeld[kachel] != 0:
        print("Ungültiger Zug für Belohnungsfunktion: Feld bereits besetzt.")
        return 0.0
    
    gegner = -spieler
    belohnung = 0.0

    for muster in siegesmuster:

        if kachel not in muster:
            continue
        
        felder = [spielfeld[i] for i in muster]
        if felder.count(spieler) == 2 and felder.count(gegner) == 0:
           belohnung += 1  # Macht einen Gewinnenden Zug

    return belohnung

while True:
    legal_moves = spiel.gib_legale_zuege()
    if not legal_moves:
        print("Unentschieden!")
        break

    if aktuellerSpieler == 1:  # Agent
        kachel, einschaetzungen = agent.gib_besten_zug(spiel.feld, legal_moves, zufallsChance=0)
        #for i, einschaetzung in enumerate(einschaetzungen):
            #print(f"Agent bewertet Feld {i} mit: ", einschaetzung.item())
        print(f"Agent setzt auf Feld {kachel}")
        print(f"Erwartete Belohnung für Agent: {belohnung_fuer_block(spiel.feld, kachel, aktuellerSpieler) + macht_gewinnenden_zug(spiel.feld, kachel, aktuellerSpieler)}")
    else:  # Human
        while True:
            try:
                kachel = int(input(f"Waehle dein Feld (0-8): "))
                if kachel in legal_moves:
                    break
                else:
                    print("Ungültiger Zug, versuche es erneut.")
            except:
                print("Ungültige Eingabe, nur Zahlen 0-8 erlaubt.")

    # Zug machen
    spiel.mache_zug(kachel, aktuellerSpieler)
    spiel.zeige_feld()

    # Prüfe Sieg oder Unentschieden
    sieger = spiel.suche_sieger()
    unentschieden = spiel.pruefe_unentschieden()
    if sieger != 0:
        if sieger == 1:
            print("Agent hat gewonnen!")
        else:
            print("Du hast gewonnen!")
        break
    elif unentschieden:
        print("Unentschieden!")
        break

    # Spieler wechseln
    aktuellerSpieler *= -1
