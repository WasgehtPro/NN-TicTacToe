import os
import sys
import time

import pygame
import torch

from agent import Tic_Tac_Toe_Agent, device
from tictactoe import tictactoe


MODEL_FILENAME = os.path.join(os.path.dirname(__file__), os.pardir, "tic_tac_toe_model_V3.pth")


class Schaltflaeche:
	def __init__(self, rect, text, schrift, bg=(200, 200, 200), fg=(0, 0, 0)):
		self.rect = pygame.Rect(rect)
		self.text = text
		self.schrift = schrift
		self.bg = bg
		self.fg = fg

	def zeichnen(self, flaeche):
		pygame.draw.rect(flaeche, self.bg, self.rect)
		txt = self.schrift.render(self.text, True, self.fg)
		txt_rect = txt.get_rect(center=self.rect.center)
		flaeche.blit(txt, txt_rect)

	def gedrueckt(self, pos):
		return self.rect.collidepoint(pos)


def lade_agent():
	agent = Tic_Tac_Toe_Agent().to(device)
	if os.path.exists(MODEL_FILENAME):
		try:
			agent.load_state_dict(torch.load(MODEL_FILENAME, map_location=device))
			print("Gespeichertes Modell geladen.")
		except Exception as e:
			print("Fehler beim Laden des Modells:", e)
	else:
		print("Kein gespeichertes Modell gefunden. Agent spielt mit initialisierten Gewichten.")
	return agent


def haupt():
	pygame.init()
	groesse = 600
	bildschirm = pygame.display.set_mode((groesse, groesse))
	pygame.display.set_caption("Tic-Tac-Toe")
	uhr = pygame.time.Clock()

	schrift = pygame.font.SysFont(None, 36)
	grosse_schrift = pygame.font.SysFont(None, 56)

	agent = lade_agent()
	spiel = tictactoe(3, 3, 3)

	# Menüzustand: Symbol wählen (zwei Optionen). X beginnt immer.
	waehlen = True
	mensch_spieler = 1  # -1 -> O, 1 -> X (Standard X)
	mensch_beginnt = True

	# Schaltflächen (nur zwei Optionen)
	knopf_x = Schaltflaeche((90, 240, 420, 80), "Als X spielen (du beginnst)", schrift)
	knopf_o = Schaltflaeche((90, 340, 420, 80), "Als O spielen (Agent beginnt)", schrift)

	# Spielbrett Layout
	abstand = 40
	brett_groesse = groesse - abstand * 2
	zellen_groesse = brett_groesse // 3
	ursprung = (abstand, abstand)

	def spiel_zuruecksetzen():
		spiel.leere_feld()

	spiel_zuruecksetzen()

	laufend = True
	spiel_beendet = False
	ergebnis_text = ""

	aktueller_spieler = 1

	def zeichne():
		# Zeichnen
		bildschirm.fill((240, 240, 240))

		if waehlen:
			titel = grosse_schrift.render("Wähle dein Symbol (X beginnt)", True, (10, 10, 10))
			bildschirm.blit(titel, (groesse // 2 - titel.get_width() // 2, 140))
			knopf_x.zeichnen(bildschirm)
			knopf_o.zeichnen(bildschirm)
		else:
			# Brett Hintergrund
			pygame.draw.rect(bildschirm, (255, 255, 255), (ursprung[0], ursprung[1], brett_groesse, brett_groesse))
			# Linien
			for i in range(1, 3):
				x = ursprung[0] + i * zellen_groesse
				pygame.draw.line(bildschirm, (0, 0, 0), (x, ursprung[1]), (x, ursprung[1] + brett_groesse), 4)
				y = ursprung[1] + i * zellen_groesse
				pygame.draw.line(bildschirm, (0, 0, 0), (ursprung[0], y), (ursprung[0] + brett_groesse, y), 4)

			# Symbole zeichnen
			for i, v in enumerate(spiel.feld):
				zeile = i // 3
				spalte = i % 3
				cx = ursprung[0] + spalte * zellen_groesse + zellen_groesse // 2
				cy = ursprung[1] + zeile * zellen_groesse + zellen_groesse // 2
				if v == 1:
					offset = zellen_groesse // 4
					pygame.draw.line(bildschirm, (200, 30, 30), (cx - offset, cy - offset), (cx + offset, cy + offset), 8)
					pygame.draw.line(bildschirm, (200, 30, 30), (cx - offset, cy + offset), (cx + offset, cy - offset), 8)
				elif v == -1:
					pygame.draw.circle(bildschirm, (30, 30, 200), (cx, cy), zellen_groesse // 3, 8)

			# Anzeige wer dran ist
			zug_text = "Du bist dran" if aktueller_spieler == mensch_spieler else "Agent ist dran"
			zug_render = schrift.render(zug_text, True, (10, 10, 10))
			bildschirm.blit(zug_render, (groesse // 2 - zug_render.get_width() // 2, groesse - 40))

			if spiel_beendet:
				overlay = pygame.Surface((groesse, groesse), pygame.SRCALPHA)
				overlay.fill((0, 0, 0, 120))
				bildschirm.blit(overlay, (0, 0))
				res = grosse_schrift.render(ergebnis_text, True, (255, 255, 255))
				bildschirm.blit(res, (groesse // 2 - res.get_width() // 2, groesse // 2 - 80))
				# Neues Spiel und Beenden Schaltflächen
				rematch_rect = pygame.Rect(0, groesse - 100, groesse // 2, 100)
				quit_rect = pygame.Rect(groesse // 2, groesse - 100, groesse // 2, 100)
				pygame.draw.rect(bildschirm, (50, 150, 50), rematch_rect)
				pygame.draw.rect(bildschirm, (150, 50, 50), quit_rect)
				neu = schrift.render("Neues Spiel", True, (255, 255, 255))
				beenden = schrift.render("Beenden", True, (255, 255, 255))
				bildschirm.blit(neu, (rematch_rect.centerx - neu.get_width() // 2, rematch_rect.centery - neu.get_height() // 2))
				bildschirm.blit(beenden, (quit_rect.centerx - beenden.get_width() // 2, quit_rect.centery - beenden.get_height() // 2))


	while laufend:
		for ereignis in pygame.event.get():
			if ereignis.type == pygame.QUIT:
				laufend = False
			elif ereignis.type == pygame.MOUSEBUTTONDOWN and ereignis.button == 1:
				pos = ereignis.pos
				if waehlen:
					if knopf_x.gedrueckt(pos):
						mensch_spieler = 1
						mensch_beginnt = True  # X beginnt immer
						waehlen = False
						aktueller_spieler = mensch_spieler if mensch_beginnt else -mensch_spieler
					elif knopf_o.gedrueckt(pos):
						mensch_spieler = -1
						mensch_beginnt = False  # Agent (X) beginnt
						waehlen = False
						aktueller_spieler = mensch_spieler if mensch_beginnt else -mensch_spieler
				elif spiel_beendet:
					# Klicks für neues Spiel / Beenden
					x, y = pos
					if y > groesse - 100:
						if x < groesse // 2:
							waehlen = True
							spiel_zuruecksetzen()
							spiel_beendet = False
						else:
							laufend = False
				else:
					# Klick auf Feld -> Zug des Spielers
					mx, my = pos
					gx, gy = ursprung
					if gx <= mx <= gx + brett_groesse and gy <= my <= gy + brett_groesse:
						spalte = (mx - gx) // zellen_groesse
						zeile = (my - gy) // zellen_groesse
						idx = int(zeile * 3 + spalte)
						if spiel.mache_zug(idx, aktueller_spieler):
							# nach Spielzug des Menschen prüfen
							sieger = spiel.suche_sieger()
							if sieger != 0 or spiel.pruefe_unentschieden():
								spiel_beendet = True
								if sieger == mensch_spieler:
									ergebnis_text = "Du hast gewonnen!"
								elif sieger == -mensch_spieler:
									ergebnis_text = "Agent hat gewonnen!"
								else:
									ergebnis_text = "Unentschieden!"
							else:
								aktueller_spieler = -aktueller_spieler
							# Bildschirm sofort zeichnen nach menschlichem Zug
							zeichne()
							pygame.display.flip()

		# Agentzug falls der Agent an der Reihe ist
		if not waehlen and not spiel_beendet and aktueller_spieler != mensch_spieler:
			legale_zuege = spiel.gib_legale_zuege()
			if legale_zuege:
				kachel, _ = agent.gib_besten_zug(spiel.feld, legale_zuege, zufallsChance=0)
				spiel.mache_zug(kachel, aktueller_spieler)
				# Bildschirm sofort zeichnen nach KI-Zug
				zeichne()
				pygame.display.flip()
				sieger = spiel.suche_sieger()
				if sieger != 0 or spiel.pruefe_unentschieden():
					spiel_beendet = True
					if sieger == mensch_spieler:
						ergebnis_text = "Du hast gewonnen!"
					elif sieger == -mensch_spieler:
						ergebnis_text = "Agent hat gewonnen!"
					else:
						ergebnis_text = "Unentschieden!"
				else:
					aktueller_spieler = -aktueller_spieler
		zeichne()

		pygame.display.flip()
		uhr.tick(30)

	pygame.quit()


if __name__ == "__main__":
	haupt()

