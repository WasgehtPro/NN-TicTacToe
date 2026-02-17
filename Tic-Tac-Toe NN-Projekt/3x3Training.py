import torch
import torch.nn as nn
import torch.optim as optim
import os
from agent import Tic_Tac_Toe_Agent, device
from tictactoe import tictactoe
import random

model_path = "tic_tac_toe_model.pth"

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
zufallsChance = float(input("Chance für zufälligen Zug (0-100): "))
gamma = float(input("Gamma (Faktor für zukünftige Belohnungen, 0-1): "))
epsilon_decay = float(input("Optional: Faktor um zufällige Chance pro Spiel zu reduzieren (0-1, z.B. 0.995): "))
print("---------------------------")

# --- Funktion für Block-Belohnung ---
def reward_for_block(state, agent_player=1):

    #Kleine Belohnung, wenn der Agent einen drohenden Gewinn des Gegners blockt.
    opponent = -agent_player
    reward = 0.0
    for pattern in tictactoe().siegesmuster:
        values = [state[i] for i in pattern]
        if values.count(opponent) == 2 and values.count(0) == 1:
            reward += 0.5  # Blockt eine drohende Linie
    return reward

spiel_index = 1

print("Training läuft... (Strg+C zum Beenden)")

# Fortlaufendes Training
try:
    while True:
        # Spiel starten
        spiel = tictactoe(3, 3, 3)
        aktuellerSpieler = 1  # Agent startet immer
        spielverlauf = []     # speichert state, action, player
        spiel_ergebnis = False

        # Episode spielen
        while not spiel_ergebnis:
            state = spiel.feld.copy()
            legal_moves = spiel.gib_legale_zuege()

            if not legal_moves:  # kein legaler Zug mehr
                spiel_ergebnis = 0  # Unentschieden
                break

            # Zug auswählen (Self-Play)
            kachel, _ = agent.gib_besten_zug(state, legal_moves, zufallsChance)

            # speichere Schritt für Q-Learning (nur Agent)
            if aktuellerSpieler == 1:
                spielverlauf.append([state, kachel, aktuellerSpieler])

            # Zug machen
            spiel.mache_zug(kachel, aktuellerSpieler)

            # Prüfe Spielende
            sieger = spiel.suche_sieger()
            unentschieden = spiel.pruefe_unentschieden()
            spiel_ergebnis = sieger if sieger != 0 else (0 if unentschieden else None)

            # Spieler wechseln (Self-Play: Spieler vertauschen)
            aktuellerSpieler *= -1

        # Belohnungen berechnen
        if spiel_ergebnis == 0:
            final_reward = 1.0  # Unentschieden
        else:
            final_reward = 2.0  # Gewinner belohnen

        # Alle Targets vorberechnen
        next_q = 0
        targets = []
        for state, action, player in reversed(spielverlauf):
            state_tensor = torch.tensor(state, dtype=torch.float32, device=device)
            q_values = agent(state_tensor)
            target = q_values.detach().clone()

            # Reward abhängig vom Spieler + Block-Belohnung
            if player == 1:
                reward = final_reward if spiel_ergebnis == player else (-2.0 if spiel_ergebnis == -player else 0.0)
                reward += reward_for_block(state, agent_player=1)
            else:
                reward = -final_reward if spiel_ergebnis == player else (2.0 if spiel_ergebnis == -player else 0.0)

            # Q-Learning Update (einschaetzungen)
            target[action] = reward + gamma * next_q
            targets.append((state_tensor, target))
            next_q = torch.max(target).item()

        # Alle Updates durchführen
        for state_tensor, target in reversed(targets):
            optimizer.zero_grad()
            q_values = agent(state_tensor)
            loss = loss_fn(q_values, target.to(device))
            loss.backward()
            optimizer.step()

        # Zufallschance langsam reduzieren
        zufallsChance = max(0, zufallsChance * epsilon_decay)

        # Fortschritt anzeigen
        if spiel_index % 10 == 0:
            print(f"Trainingsspiel {spiel_index} abgeschlossen. ZufallsChance: {zufallsChance:.2f}")

        spiel_index += 1

except KeyboardInterrupt:
    print("\nTraining beendet durch Benutzer.")

# --- Modell speichern ---
torch.save(agent.state_dict(), model_path)
print(f"Modell gespeichert unter '{model_path}'.")
