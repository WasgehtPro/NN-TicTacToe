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
    
    def feld_zu_array(self, feld, spieler):
        """Gebe ein Array zurück, in dem jedes Spielfeld durch 3 Werte kodiert ist.

        Kodierung pro Feld (jeweils 3 Werte):
        - [-1] (O)   -> [1, 0, 0]
        - [0]  (leer)-> [0, 1, 0]
        - [1]  (X)   -> [0, 0, 1]

        Für ein 3x3-Brett ergibt das eine Liste mit 27 Einträgen.
        """
        out = []
        for v in feld:
            if v == -1:
                out.extend([1, 0, 0])
            elif v == 0:
                out.extend([0, 1, 0])
            elif v == 1:
                out.extend([0, 0, 1])
            else:
                # unbekannter Wert: als leer behandeln
                out.extend([0, 1, 0])

        if spieler == 1:
            out.append(0)
        else:
            out.append(1)

        return out

    def array_zu_feld(self, arr):
        """Konvertiere ein 3-Zustände-pro-Feld-Array zurück in das interne Feld-Layout.

        Erwartet eine Liste/iterable mit Länge = 3 * (laenge * hoehe) (z.B. 27 für 3x3).
        Kodierung per Feld (je 3 Werte): [1,0,0] -> -1 (O), [0,1,0] -> 0 (leer), [0,0,1] -> 1 (X).
        Bei unsicherer Eingabe wird der Index des maximalen Werts verwendet.
        """
        erwartete_laenge = 3 * (self.laenge * self.hoehe)
        # Akzeptiere auch Arrays mit zusätzlichem Spieler-Bit (Länge erwartete_laenge+1)
        if len(arr) not in (erwartete_laenge, erwartete_laenge + 1):
            raise ValueError(f"Array muss Länge {erwartete_laenge} oder {erwartete_laenge+1} haben, ist aber {len(arr)}")

        feld = []
        for i in range(0, len(arr), 3):
            tripel = list(arr[i:i+3])
            # Schutz: falls Werte nicht exakt 0/1 sind, nimm Index des Maximalwerts
            m = max(tripel)
            if m == 0:
                # alle null -> leer
                feld.append(0)
                continue
            idx = tripel.index(m)
            if idx == 0:
                feld.append(-1)
            elif idx == 1:
                feld.append(0)
            else:
                feld.append(1)

        return feld