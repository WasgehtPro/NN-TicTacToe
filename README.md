# NN-TicTacToe

Ein Neurales Netz, welches Tic-Tac-Toe spielt implementiert mit PyTorch.

## Installation

```bash
pip install -r requirements.txt
```

## Nutzung

### KI Modell Trainieren
```bash
cd "Tic-Tac-Toe NN-Projekt"
python 3x3TrainingV2.py
```

### Gegen die KI spielen.
```bash
cd "Tic-Tac-Toe NN-Projekt"
python Spielen.py
```

## Dependencies

- **pygame**: Visuelles Overlay für Demo
- **torch**: Framework für KI
- **Python standard Bibliotheken**: `os`, `random`, `datetime`

## Project Struktur

- `tictactoe.py` - Spiel Engine + Logik
- `agent.py` - Neurales Netz (Agent) auf Basis von PyTorch
- `3x3TrainingV2.py` - Training Script für den Agenten
- `Spielen.py` - Interaktive Demo mit Pygame, um gegen den Agenten zu Spielen
- `tic_tac_toe_model_V2.pth` - Trainierte Modell Gewichtungen

## Funktionen

- Selbstlernendes Training durch Q-Learning
- Konfigurierbare Explorationsrate und -abnahme
- Belohnungssystem für Siege, Unentschieden und Blockierzüge
- Interaktives Spielen gegen die trainierte KI