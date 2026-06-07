# crea_pdf_prova.py  (facoltativo)  —  pip install reportlab
# Crea un piccolo manuale.pdf di 2 pagine per provare il RAG dell'esercizio 4.
from reportlab.pdfgen import canvas

c = canvas.Canvas("manuale.pdf")
# pagina 1
c.drawString(72, 800, "Manuale Prodotto X - Guida rapida")
c.drawString(72, 770, "La garanzia del prodotto dura 24 mesi dalla data d'acquisto.")
c.drawString(72, 740, "Per resettare il dispositivo, tieni premuto il tasto")
c.drawString(72, 725, "di accensione per 10 secondi.")
c.showPage()
# pagina 2
c.drawString(72, 800, "Assistenza e contatti")
c.drawString(72, 770, "L'assistenza telefonica è attiva dal lunedì al venerdì, 9-18.")
c.drawString(72, 740, "La batteria si sostituisce aprendo lo sportello posteriore.")
c.save()
print("Creato manuale.pdf (2 pagine)")
