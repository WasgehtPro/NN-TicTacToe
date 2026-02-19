class tictactoe:
    def __init__(self, laenge=3, hoehe=3, linienlaenge=3):
        self.laenge = laenge
        self.hoehe = hoehe
        self.linienlaenge = linienlaenge

        self.feld = [0] * (laenge * hoehe)
        self.siegesmuster = self.generiere_siegesmuster()  # berechnet alle Sieg-Kombinationen beim Start

    def generiere_siegesmuster(self):
        print("Generiere Siegsmuster...")
        muster = []

        # Horizontale Linien
        for r in range(self.hoehe):
            for c in range(self.laenge - self.linienlaenge + 1):
                linie = [r * self.laenge + c + i for i in range(self.linienlaenge)]
                muster.append(linie)

        # Vertikale Linien
        for c in range(self.laenge):
            for r in range(self.hoehe - self.linienlaenge + 1):
                linie = [(r + i) * self.laenge + c for i in range(self.linienlaenge)]
                muster.append(linie)

        # Diagonale unten-rechts
        for r in range(self.hoehe - self.linienlaenge + 1):
            for c in range(self.laenge - self.linienlaenge + 1):
                linie = [(r + i) * self.laenge + (c + i) for i in range(self.linienlaenge)]
                muster.append(linie)

        # Diagonale unten-links
        for r in range(self.hoehe - self.linienlaenge + 1):
            for c in range(self.linienlaenge - 1, self.laenge):
                linie = [(r + i) * self.laenge + (c - i) for i in range(self.linienlaenge)]
                muster.append(linie)

        return muster

    def leere_feld(self):
        self.feld = [0] * (self.laenge * self.hoehe)

    def zeige_feld(self):
        ausgabe = ""
        for i, kachel in enumerate(self.feld):
            symbol = "X" if kachel == 1 else "O" if kachel == -1 else str(i)
            ausgabe += symbol
            if (i + 1) % self.laenge != 0:
                ausgabe += " | "
            else:
                ausgabe += "\n"
                if i + 1 != len(self.feld):
                    ausgabe += "---" * self.laenge + "\n"
        print(ausgabe)

    def suche_sieger(self):
        for spieler in [1, -1]:  # checke beide Spieler
            for muster in self.siegesmuster:
                if all(self.feld[i] == spieler for i in muster):
                    return spieler
        return 0

    def gib_legale_zuege(self):
        return [i for i, kachel in enumerate(self.feld) if kachel == 0]

    def pruefe_unentschieden(self):
        return all(kachel != 0 for kachel in self.feld)
    
    def pruefe_spielende(self):
        sieger = self.suche_sieger()
        if sieger != 0:
            return sieger
        elif self.pruefe_unentschieden():
            return 0
        else:
            return None

    def mache_zug(self, kachel, spieler):
        # nur leere Felder besetzen
        if self.feld[kachel] == 0:
            self.feld[kachel] = spieler
            return True
        return False