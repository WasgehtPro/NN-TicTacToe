import torch
import torch.nn as nn
import torch.optim as optim
import os
from agent import Tic_Tac_Toe_Agent, device, print_device_info
from tictactoe import tictactoe
import random
import datetime

model_path = "tic_tac_toe_model_V2.pth"

print_device_info()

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
CHANCE = 80.0
REDUKTION = 0.995
GAMMA = 0.95
SPIELE = 10000

chance_input = input("Chance für zufälligen Zug (0-100) [Standard: " + str(CHANCE) + "]: ")
zufallsChance = float(chance_input) if chance_input else CHANCE

reduktion_input = input("Faktor um zufällige Chance pro Spiel zu reduzieren [Standard: " + str(REDUKTION) + "]: ")
zufallsReduktion = float(reduktion_input) if reduktion_input else REDUKTION

gamma_input = input("Gamma (Faktor für zukünftige Belohnungen, 0-1) [Standard: " + str(GAMMA) + "]: ")
gamma = float(gamma_input) if gamma_input else GAMMA

spiele_input = input("Wie viele Trainingsspiele (Zyklen) sollen laufen? [Standard: " + str(SPIELE) + "]: ")
max_spiele = int(spiele_input) if spiele_input else SPIELE

print(f"Zufallschance: {zufallsChance}, Reduktionsfaktor: {zufallsReduktion}, Gamma: {gamma}, Spiele: {max_spiele}")
print("---------------------------")

spiel_index = 1
spieler0Siege = 0
spielerXSiege = 0
unentschieden = 0
spiel = tictactoe(3, 3, 3)
print("Training läuft... (Strg+C zum Beenden)")
zyklus_start = datetime.datetime.now()


def reward_for_block(state, siegesmuster, agent_player=1):
    opponent = -agent_player
    reward = 0.0
    for pattern in siegesmuster:
        values = [state[i] for i in pattern]
        if values.count(opponent) == 2 and values.count(0) == 1:
            reward += 0.5
    return reward

# Fortlaufendes Training
try:
    while spiel_index <= max_spiele:
        # Spiel initialisieren
        spiel.leere_feld()
        spielerAmZug = 1
        spiel_ergebnis = None
        spielverlauf = []

        while spiel_ergebnis is None:
            state = spiel.feld.copy()
            legale_zuege = spiel.gib_legale_zuege()

            if not legale_zuege:
                spiel_ergebnis = 0
                break

            if spielerAmZug == 1:
                spielzug, _ = agent.gib_besten_zug(state, legale_zuege, zufallsChance)
                spielverlauf.append((state, spielzug))
            else:
                spielzug = random.choice(legale_zuege)

            spiel.mache_zug(spielzug, spielerAmZug)
            spiel_ergebnis = spiel.pruefe_spielende()
            spielerAmZug *= -1

        if spiel_ergebnis == 0:
            final_reward = 1.0
        elif spiel_ergebnis == 1:
            final_reward = 2.0
        else:
            final_reward = -2.0

        next_q = 0.0
        targets = []
        for state, action in reversed(spielverlauf):
            state_tensor = torch.tensor(state, dtype=torch.float32, device=device)
            q_values = agent(state_tensor)
            target = q_values.detach().clone()
            reward = final_reward + reward_for_block(state, spiel.siegesmuster, agent_player=1)
            target[action] = reward + gamma * next_q
            targets.append((state_tensor, target))
            next_q = torch.max(target).item()

        for state_tensor, target in reversed(targets):
            optimizer.zero_grad()
            q_values = agent(state_tensor)
            loss = loss_fn(q_values, target.to(device))
            loss.backward()
            optimizer.step()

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