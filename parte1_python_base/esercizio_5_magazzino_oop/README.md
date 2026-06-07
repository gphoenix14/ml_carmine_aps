# Esercizio 5 — Mini-gestionale di magazzino (OOP)

> Voce
> **OBIETTIVO**  
> È il progetto che chiude la Parte 1: integra tutto. Costruiremo un gestionale di magazzino basato sulla programmazione a oggetti, con una gerarchia di classi (prodotti generici e deperibili), un'eccezione personalizzata, la persistenza su JSON e un menu testuale per usarlo. È il tipico programma CRUD (Crea, Leggi, Aggiorna, Elimina) alla base di innumerevoli applicazioni reali.

## Cosa costruiamo

Un'applicazione interattiva. Ecco un esempio della parte automatica (creazione di prodotti e calcoli), i cui output sono reali:

*Output del nucleo a oggetti*

*Output:*
```text
[A1] Vite M4: 2000 pz x 0.05 EUR = 100.00 EUR
[B2] Latte: 3 pz x 1.20 EUR = 3.60 EUR (scade il 2026-06-10)
[C3] Martello: 4 pz x 8.90 EUR = 35.60 EUR
Valore totale magazzino: 139.20 EUR
Sotto scorta (<5): ['Latte', 'Martello']
Errore gestito: Codice Z9 inesistente
```

## Analisi: scomponiamo il problema

Nell'OOP si ragiona per **oggetti**: individuiamo le "cose" del dominio e le loro responsabilità.

- **`Prodotto`** — modella un articolo: codice, nome, prezzo, quantità; sa calcolare il proprio valore e descriversi.
- **`ProdottoDeperibile`** — un prodotto *con scadenza*: eredita da `Prodotto` e ne specializza la descrizione (polimorfismo).
- **`ProdottoNonTrovato`** — un'eccezione personalizzata per le operazioni su codici inesistenti.
- **`Magazzino`** — contiene i prodotti (in un dizionario) e offre le operazioni: aggiungi, rimuovi, valore totale, sotto scorta.
- **Persistenza** — salvare e ricaricare il magazzino su un file JSON.
- **Menu** — un ciclo che mette tutto in mano all'utente.

## Costruzione passo per passo

### Passo 1 — La classe Prodotto

Una **classe** è lo *stampo*; ogni prodotto concreto sarà un *oggetto* (istanza) di quella classe. Il metodo speciale `__init__` (il **costruttore**) viene eseguito alla creazione e inizializza gli **attributi**. `self` è il riferimento all'oggetto su cui si sta lavorando: ogni attributo vive in `self`.

```python
class Prodotto:
    def __init__(self, codice, nome, prezzo, quantita):
        self.codice = codice
        self.nome = nome
        self.prezzo = prezzo
        self.quantita = quantita

p = Prodotto("A1", "Vite M4", 0.05, 2000)
print(p.nome, p.quantita)   # accesso agli attributi
```
*Output:*
```text
Vite M4 2000
```

### Passo 2 — Comportamenti: i metodi valore() e __str__

Oltre ai dati, un oggetto ha **comportamenti** (i *metodi*). `valore()` calcola prezzo × quantità. `__str__` è un altro metodo speciale: definisce come l'oggetto si trasforma in **testo** quando lo si stampa, così `print(prodotto)` mostra una riga leggibile invece di un criptico indirizzo di memoria.

```python
class Prodotto:
    def __init__(self, codice, nome, prezzo, quantita):
        self.codice = codice
        self.nome = nome
        self.prezzo = prezzo
        self.quantita = quantita

    def valore(self):
        return self.prezzo * self.quantita

    def __str__(self):
        return f"[{self.codice}] {self.nome}: {self.quantita} pz x {self.prezzo:.2f} EUR = {self.valore():.2f} EUR"

p = Prodotto("A1", "Vite M4", 0.05, 2000)
print(p)                 # usa __str__
print(p.valore())        # 100.0
```
*Output:*
```text
[A1] Vite M4: 2000 pz x 0.05 EUR = 100.00 EUR
100.0
```
> **NOTA**  
> Dentro __str__ chiamiamo self.valore(): un metodo può usarne un altro dello stesso oggetto. È l'incapsulamento in azione — dati e logica che li riguardano vivono insieme, nello stesso oggetto.

### Passo 3 — Ereditarietà e polimorfismo: ProdottoDeperibile

Alcuni prodotti hanno una **scadenza**. Invece di riscrivere tutto, creiamo una *sottoclasse* che **eredita** da `Prodotto` e aggiunge solo ciò che la distingue. `super().__init__(...)` richiama il costruttore della classe madre per non duplicare codice; poi aggiungiamo l'attributo `scadenza`. Ridefinendo `__str__` otteniamo il **polimorfismo**: lo stesso `print(prodotto)` produce un risultato diverso a seconda del tipo reale dell'oggetto.

```python
class ProdottoDeperibile(Prodotto):          # eredita da Prodotto
    def __init__(self, codice, nome, prezzo, quantita, scadenza):
        super().__init__(codice, nome, prezzo, quantita)   # riusa il costruttore
        self.scadenza = scadenza

    def __str__(self):                       # override: comportamento specializzato
        return super().__str__() + f" (scade il {self.scadenza})"

latte = ProdottoDeperibile("B2", "Latte", 1.20, 3, "2026-06-10")
print(latte)              # __str__ specializzato
print(latte.valore())     # metodo EREDITATO da Prodotto: 3.6
```
*Output:*
```text
[B2] Latte: 3 pz x 1.20 EUR = 3.60 EUR (scade il 2026-06-10)
3.5999999999999996
```
> **NOTA**  
> latte.valore() stampa 3.5999999999999996: è la classica imprecisione dei numeri in virgola mobile (1.20 * 3), non un errore di logica. Quando il valore va mostrato, lo si formatta con :.2f (come fa __str__); per i confronti tra float si usa una tolleranza. È un promemoria utile per tutto il corso.
Questa è l'essenza dei **tre pilastri** dell'OOP: *incapsulamento* (dati e metodi insieme), *ereditarietà* (`ProdottoDeperibile` riusa `Prodotto`), *polimorfismo* (lo stesso `__str__` si comporta diversamente). `latte.valore()` funziona pur non essendo ridefinito: è stato **ereditato**.

### Passo 4 — Un'eccezione personalizzata

Per segnalare un'operazione su un codice inesistente creiamo una nostra **eccezione**: basta una classe che eredita da `Exception`. Sollevarla con `raise` rende il codice chiaro e permette a chi lo usa di gestire *quel* caso specifico con `except`.

```python
class ProdottoNonTrovato(Exception):
    """Sollevata quando si opera su un codice non presente in magazzino."""
    pass
```

### Passo 5 — La classe Magazzino

Il `Magazzino` *contiene* i prodotti. Usiamo un **dizionario** `codice -> Prodotto`: l'accesso per codice è immediato. I metodi offrono le operazioni di gestione. Nota come `valore_totale` e `sotto_scorta` usino una comprehension sui prodotti contenuti.

```python
class Magazzino:
    def __init__(self):
        self.prodotti = {}      # codice -> oggetto Prodotto

    def aggiungi(self, prodotto):
        self.prodotti[prodotto.codice] = prodotto

    def rimuovi(self, codice):
        if codice not in self.prodotti:
            raise ProdottoNonTrovato(f"Codice {codice} inesistente")
        del self.prodotti[codice]

    def valore_totale(self):
        return sum(p.valore() for p in self.prodotti.values())

    def sotto_scorta(self, soglia=5):
        return [p for p in self.prodotti.values() if p.quantita < soglia]
```
Proviamo il magazzino con qualche prodotto. La cosa notevole: il ciclo di stampa è **uno solo**, ma ogni oggetto si descrive secondo il proprio tipo — i deperibili mostrano la scadenza, gli altri no. Questo è il polimorfismo che lavora per noi.

```python
m = Magazzino()
m.aggiungi(Prodotto("A1", "Vite M4", 0.05, 2000))
m.aggiungi(ProdottoDeperibile("B2", "Latte", 1.20, 3, "2026-06-10"))
m.aggiungi(Prodotto("C3", "Martello", 8.90, 4))

for p in m.prodotti.values():
    print(p)
print(f"Valore totale magazzino: {m.valore_totale():.2f} EUR")
print("Sotto scorta (<5):", [p.nome for p in m.sotto_scorta()])

try:
    m.rimuovi("Z9")
except ProdottoNonTrovato as e:
    print("Errore gestito:", e)
```
*Output:*
```text
[A1] Vite M4: 2000 pz x 0.05 EUR = 100.00 EUR
[B2] Latte: 3 pz x 1.20 EUR = 3.60 EUR (scade il 2026-06-10)
[C3] Martello: 4 pz x 8.90 EUR = 35.60 EUR
Valore totale magazzino: 139.20 EUR
Sotto scorta (<5): ['Latte', 'Martello']
Errore gestito: Codice Z9 inesistente
```

### Passo 6 — Persistenza su JSON

Finché i dati vivono solo in memoria, alla chiusura del programma spariscono. Per **salvarli** servono due ingredienti: ogni prodotto deve sapersi convertire in un dizionario (`to_dict`), e il magazzino deve saper salvare/caricare la lista. In fase di caricamento, il campo `tipo` ci dice quale classe ricostruire — un piccolo *factory*.

```python
import json

class Prodotto:
    # ... (come sopra) ...
    def to_dict(self):
        return {"tipo": "Prodotto", "codice": self.codice, "nome": self.nome,
                "prezzo": self.prezzo, "quantita": self.quantita}

class ProdottoDeperibile(Prodotto):
    # ... (come sopra) ...
    def to_dict(self):
        d = super().to_dict()           # riuso, poi aggiungo/modifico
        d["tipo"] = "ProdottoDeperibile"
        d["scadenza"] = self.scadenza
        return d

def crea_da_dict(d):
    """Factory: ricostruisce l'oggetto giusto a partire dal dizionario."""
    if d["tipo"] == "ProdottoDeperibile":
        return ProdottoDeperibile(d["codice"], d["nome"], d["prezzo"], d["quantita"], d["scadenza"])
    return Prodotto(d["codice"], d["nome"], d["prezzo"], d["quantita"])
```
E i due metodi del magazzino per salvare e caricare. Il salvataggio trasforma ogni prodotto nel suo dizionario; il caricamento fa il percorso inverso, gestendo con grazia il caso «file ancora inesistente» (prima esecuzione).

```python
class Magazzino:
    # ... (come sopra) ...
    def salva(self, percorso="magazzino.json"):
        dati = [p.to_dict() for p in self.prodotti.values()]
        with open(percorso, "w", encoding="utf-8") as f:
            json.dump(dati, f, indent=2, ensure_ascii=False)

    def carica(self, percorso="magazzino.json"):
        try:
            with open(percorso, encoding="utf-8") as f:
                for d in json.load(f):
                    self.aggiungi(crea_da_dict(d))
        except FileNotFoundError:
            pass     # prima esecuzione: magazzino vuoto, nessun problema
```

### Passo 7 — Il menu a riga di comando

L'ultimo pezzo trasforma le classi in un'**applicazione**: un ciclo `while` mostra il menu, legge la scelta e chiama l'operazione giusta. Qui si incontrano *tutti* gli argomenti della Parte 1: controllo di flusso, funzioni, dizionari, eccezioni, file.

```python
def menu():
    mag = Magazzino()
    mag.carica()      # riparte dai dati salvati, se esistono

    while True:
        print("\n1) Elenca  2) Aggiungi  3) Rimuovi  4) Valore totale  0) Esci")
        scelta = input("Scelta > ").strip()

        if scelta == "1":
            for p in mag.prodotti.values():
                print(p)
        elif scelta == "2":
            codice = input("Codice: ").strip()
            nome = input("Nome: ").strip()
            try:
                prezzo = float(input("Prezzo: "))
                quantita = int(input("Quantita: "))
            except ValueError:
                print("Prezzo/quantita non validi.")
                continue
            mag.aggiungi(Prodotto(codice, nome, prezzo, quantita))
            mag.salva()
        elif scelta == "3":
            try:
                mag.rimuovi(input("Codice da rimuovere: ").strip())
                mag.salva()
            except ProdottoNonTrovato as e:
                print("Errore:", e)
        elif scelta == "4":
            print(f"Valore totale: {mag.valore_totale():.2f} EUR")
        elif scelta == "0":
            print("Arrivederci!")
            break
        else:
            print("Scelta non valida.")

if __name__ == "__main__":
    menu()
```
Ogni modifica viene **salvata subito** (`mag.salva()`): così i dati sopravvivono alla chiusura. Il menu legge le scelte come stringhe e le smista con una catena `if/elif/else` — uno *spedizioniere* (*dispatcher*) elementare ma efficace.

## Programma completo

Ecco l'intero gestionale assemblato in un unico file, `magazzino.py`: i pezzi che hai costruito passo per passo, ora uniti e pronti da eseguire con `python magazzino.py`.

```python
import json

class ProdottoNonTrovato(Exception):
    """Sollevata quando si opera su un codice non presente in magazzino."""
    pass

class Prodotto:
    def __init__(self, codice, nome, prezzo, quantita):
        self.codice = codice
        self.nome = nome
        self.prezzo = prezzo
        self.quantita = quantita

    def valore(self):
        return self.prezzo * self.quantita

    def to_dict(self):
        return {"tipo": "Prodotto", "codice": self.codice, "nome": self.nome,
                "prezzo": self.prezzo, "quantita": self.quantita}

    def __str__(self):
        return f"[{self.codice}] {self.nome}: {self.quantita} pz x {self.prezzo:.2f} EUR = {self.valore():.2f} EUR"

class ProdottoDeperibile(Prodotto):
    def __init__(self, codice, nome, prezzo, quantita, scadenza):
        super().__init__(codice, nome, prezzo, quantita)
        self.scadenza = scadenza

    def to_dict(self):
        d = super().to_dict()
        d["tipo"] = "ProdottoDeperibile"
        d["scadenza"] = self.scadenza
        return d

    def __str__(self):
        return super().__str__() + f" (scade il {self.scadenza})"

def crea_da_dict(d):
    """Factory: ricostruisce l'oggetto giusto a partire dal dizionario."""
    if d["tipo"] == "ProdottoDeperibile":
        return ProdottoDeperibile(d["codice"], d["nome"], d["prezzo"], d["quantita"], d["scadenza"])
    return Prodotto(d["codice"], d["nome"], d["prezzo"], d["quantita"])

class Magazzino:
    def __init__(self):
        self.prodotti = {}

    def aggiungi(self, prodotto):
        self.prodotti[prodotto.codice] = prodotto

    def rimuovi(self, codice):
        if codice not in self.prodotti:
            raise ProdottoNonTrovato(f"Codice {codice} inesistente")
        del self.prodotti[codice]

    def valore_totale(self):
        return sum(p.valore() for p in self.prodotti.values())

    def sotto_scorta(self, soglia=5):
        return [p for p in self.prodotti.values() if p.quantita < soglia]

    def salva(self, percorso="magazzino.json"):
        dati = [p.to_dict() for p in self.prodotti.values()]
        with open(percorso, "w", encoding="utf-8") as f:
            json.dump(dati, f, indent=2, ensure_ascii=False)

    def carica(self, percorso="magazzino.json"):
        try:
            with open(percorso, encoding="utf-8") as f:
                for d in json.load(f):
                    self.aggiungi(crea_da_dict(d))
        except FileNotFoundError:
            pass

def menu():
    mag = Magazzino()
    mag.carica()
    while True:
        print("\n1) Elenca  2) Aggiungi  3) Rimuovi  4) Valore totale  0) Esci")
        scelta = input("Scelta > ").strip()
        if scelta == "1":
            for p in mag.prodotti.values():
                print(p)
        elif scelta == "2":
            codice = input("Codice: ").strip()
            nome = input("Nome: ").strip()
            try:
                prezzo = float(input("Prezzo: "))
                quantita = int(input("Quantita: "))
            except ValueError:
                print("Prezzo/quantita non validi.")
                continue
            mag.aggiungi(Prodotto(codice, nome, prezzo, quantita))
            mag.salva()
        elif scelta == "3":
            try:
                mag.rimuovi(input("Codice da rimuovere: ").strip())
                mag.salva()
            except ProdottoNonTrovato as e:
                print("Errore:", e)
        elif scelta == "4":
            print(f"Valore totale: {mag.valore_totale():.2f} EUR")
        elif scelta == "0":
            print("Arrivederci!")
            break
        else:
            print("Scelta non valida.")

if __name__ == "__main__":
    menu()
```
> **ERRORI COMUNI DA EVITARE**  
> Dimenticare `self`. Ogni metodo ha self come primo parametro, e gli attributi si scrivono self.nome. Ometterlo è l'errore numero uno dei principianti.  
> Non chiamare `super().__init__`. Nella sottoclasse, senza super().__init__(...) gli attributi della classe madre non vengono inizializzati.  
> Confrontare `float` con `==`. 1.20 * 3 non fa esattamente 3.6. Per i confronti usa una tolleranza; per la visualizzazione, :.2f.  
> `KeyError` in caricamento. Se il JSON ha una struttura inattesa, l'accesso d["scadenza"] può fallire: in produzione si validano i dati letti.  
> Perdere i dati. Senza chiamare salva() dopo ogni modifica, alla chiusura tutto svanisce.

## Varianti e sfide

- **Aggiorna quantità** (operazione *Update* del CRUD): un metodo `rifornisci(codice, n)` che aumenta la giacenza.
- **Una proprietà calcolata** con `@property` (es. `prodotto.esaurito` che è `True` se `quantita == 0`).
- **Avviso di scadenza:** per i deperibili, segnala quelli che scadono entro 7 giorni usando `datetime`.
- **Validazione nel costruttore:** solleva `ValueError` se prezzo o quantità sono negativi (incapsulamento dei controlli).
- **Report di magazzino** in JSON come nell'Esercizio 4: valore per categoria di prodotto.
> **COLLEGAMENTO COL RESTO DEL CORSO**  
> Hai appena usato oggetti con metodi che fanno cose (aggiungi, valore_totale). È esattamente il modello di tutte le librerie del corso: in scikit-learn (Parte 5) scriverai modello = RandomForestClassifier() e poi modello.fit(X, y) / modello.predict(X); in Keras (Parte 6) model.add(...) / model.compile(...). Capire l'OOP qui significa sentirsi a casa con tutte le librerie che verranno.
Riepilogo: cosa hai esercitato

I cinque esercizi, insieme, toccano ogni argomento della Parte 1. Usa questa tabella come *checklist*: se un concetto ti è sembrato incerto, torna all'esercizio che lo allena e rifallo senza guardare la soluzione.

> Argomento della Parte 1
> **OBIETTIVO**  
> Il prossimo passo naturale è il Progetto di fine modulo del programma (un gestionale rubrica/magazzino completo): l'Esercizio 5 ne è già una solida base. Dopodiché sei pronto per la Parte 2 — NumPy, dove le liste lasciano il posto agli array e i cicli alla vettorizzazione.
*Fine degli esercizi della Parte 1 — Python ABC. Buon codice!*

---

## Come eseguire

```bash
python soluzione.py
```

*Nessuna dipendenza esterna: serve solo Python 3.10+.*
