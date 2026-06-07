# Esercizio 2 — Indovina il numero

> Voce
> **OBIETTIVO**  
> Costruiremo il classico gioco “indovina il numero”: il programma sceglie un numero casuale tra 1 e 100, e a ogni tentativo dell'utente risponde «troppo alto» o «troppo basso», finché non lo si indovina (o finiscono i tentativi). È l'esercizio perfetto per i cicli, le funzioni e la validazione dell'input.

## Cosa costruiamo

Il gioco è interattivo, quindi mostriamo un *esempio di sessione* (le righe dopo `>` sono ciò che digita l'utente):

*Esempio di sessione*

*Output:*
```text
Indovina il numero (1-100). Hai 7 tentativi.
Tentativo 1 > 50
Troppo basso!
Tentativo 2 > 75
Troppo alto!
Tentativo 3 > sessanta
Devi inserire un numero intero.
Tentativo 3 > 62
Troppo basso!
Tentativo 4 > 70
Esatto! Indovinato in 4 tentativi.
```

## Analisi: scomponiamo il problema

- **Scegliere** un numero segreto casuale.
- **Leggere** un tentativo dall'utente, gestendo input non numerici senza che il programma vada in crash.
- **Confrontare** tentativo e segreto e dare l'indizio giusto.
- **Ripetere** finché non si indovina o si esauriscono i tentativi (ciclo).
- **Organizzare** il tutto in funzioni pulite.

## Costruzione passo per passo

### Passo 1 — Il numero segreto con random

Il modulo `random` della libreria standard genera numeri casuali. `random.randint(1, 100)` restituisce un intero tra 1 e 100, **estremi inclusi**. Lo importiamo e lo proviamo:

```python
import random

segreto = random.randint(1, 100)
print("Numero segreto (per test):", segreto)
```
> **NOTA**  
> Durante lo sviluppo può servire un numero riproducibile per ripetere sempre la stessa partita: chiama random.seed(42) una volta all'inizio. In un gioco vero, ovviamente, non si fissa il seme. Stampare il segreto, come sopra, va fatto solo per test: ricordati di togliere quella riga.

### Passo 2 — Leggere e validare il tentativo

`input()` restituisce sempre una **stringa**; per confrontarla con un numero dobbiamo convertirla con `int()`. Ma se l'utente scrive «sessanta», `int()` solleva un `ValueError` e il programma andrebbe in crash. Lo evitiamo con `try`/`except`: tentiamo la conversione, e se fallisce chiediamo di nuovo. Racchiudiamo tutto in una funzione che restituisce solo numeri validi.

```python
def leggi_tentativo(n_tentativo):
    """Chiede un intero finche' l'utente non ne fornisce uno valido."""
    while True:
        testo = input(f"Tentativo {n_tentativo} > ")
        try:
            return int(testo)            # conversione riuscita: esco subito
        except ValueError:
            print("Devi inserire un numero intero.")
```
Il `while True` con `return` all'interno è uno schema tipico: il ciclo continua a chiedere e l'unica via d'uscita è un input valido, che viene restituito con `return`. L'`except ValueError` cattura **solo** l'errore di conversione, non altri: catturare l'eccezione *giusta* è segno di codice maturo (argomento 1.7).

### Passo 3 — L'indizio: confronto e suggerimento

Una funzione che, dato il tentativo e il segreto, restituisce l'esito sotto forma di breve testo. Usiamo `if/elif/else`.

```python
def suggerimento(tentativo, segreto):
    if tentativo == segreto:
        return "esatto"
    elif tentativo < segreto:
        return "troppo basso"
    else:
        return "troppo alto"

# prova rapida
print(suggerimento(50, 73))   # troppo basso
print(suggerimento(80, 73))   # troppo alto
print(suggerimento(73, 73))   # esatto
```
*Output:*
```text
troppo basso
troppo alto
esatto
```

### Passo 4 — Il ciclo di gioco

Ora il cuore: un ciclo `for` sui tentativi disponibili. A ogni giro leggiamo un tentativo, chiediamo l'indizio e decidiamo se uscire (`break`) o continuare. Se il ciclo finisce senza indovinare, il blocco `else` del `for` — eseguito solo se **non** c'è stato `break` — comunica la sconfitta.

```python
MAX_TENTATIVI = 7

def gioca():
    segreto = random.randint(1, 100)
    print(f"Indovina il numero (1-100). Hai {MAX_TENTATIVI} tentativi.")

    for n in range(1, MAX_TENTATIVI + 1):
        tentativo = leggi_tentativo(n)
        esito = suggerimento(tentativo, segreto)
        if esito == "esatto":
            print(f"Esatto! Indovinato in {n} tentativi.")
            break
        print(esito.capitalize() + "!")
    else:
        print(f"Hai esaurito i tentativi. Il numero era {segreto}.")
```
Il `for ... else` è una particolarità di Python molto utile qui: l'`else` scatta quando il `for` termina **naturalmente** (tentativi finiti), ma viene saltato se usciamo con `break` (vittoria). `range(1, MAX_TENTATIVI + 1)` genera 1, 2, …, 7: il `+1` perché l'estremo destro è escluso.

### Passo 5 — Avvio e (facoltativo) rigiocata

Infine avviamo il gioco. Aggiungiamo la possibilità di rigiocare: un secondo ciclo `while` che chiede se continuare. `.lower()` rende la risposta insensibile alle maiuscole.

```python
if __name__ == "__main__":
    while True:
        gioca()
        ancora = input("Giochiamo ancora? (s/n) ").lower()
        if ancora != "s":
            print("Alla prossima!")
            break
```

## Programma completo

```python
import random

MAX_TENTATIVI = 7

def leggi_tentativo(n_tentativo):
    """Chiede un intero finche' l'utente non ne fornisce uno valido."""
    while True:
        try:
            return int(input(f"Tentativo {n_tentativo} > "))
        except ValueError:
            print("Devi inserire un numero intero.")

def suggerimento(tentativo, segreto):
    if tentativo == segreto:
        return "esatto"
    elif tentativo < segreto:
        return "troppo basso"
    else:
        return "troppo alto"

def gioca():
    segreto = random.randint(1, 100)
    print(f"Indovina il numero (1-100). Hai {MAX_TENTATIVI} tentativi.")
    for n in range(1, MAX_TENTATIVI + 1):
        esito = suggerimento(leggi_tentativo(n), segreto)
        if esito == "esatto":
            print(f"Esatto! Indovinato in {n} tentativi.")
            break
        print(esito.capitalize() + "!")
    else:
        print(f"Hai esaurito i tentativi. Il numero era {segreto}.")

if __name__ == "__main__":
    while True:
        gioca()
        if input("Giochiamo ancora? (s/n) ").lower() != "s":
            print("Alla prossima!")
            break
```
> **ERRORI COMUNI DA EVITARE**  
> Dimenticare il casting. input() dà una stringa: "50" == 50 è False. Converti sempre con int().  
> `except` troppo ampio. Scrivere except: (nudo) cattura qualsiasi errore, mascherando bug veri. Cattura l'eccezione specifica: except ValueError.  
> Ciclo infinito. In un while True deve sempre esistere una via d'uscita (break o return), altrimenti il programma si blocca.  
> Estremo del `range`. range(1, 7) arriva a 6, non a 7. Per 7 tentativi serve range(1, 8), cioè MAX_TENTATIVI + 1.

## Varianti e sfide

- **Difficoltà selezionabile:** chiedi all'inizio l'intervallo (1–50, 1–100, 1–1000) e calcola i tentativi consentiti.
- **Suggerimento "caldo/freddo":** in base alla distanza dal segreto, stampa «caldissimo», «caldo», «freddo».
- **A ruoli invertiti:** sei *tu* a pensare il numero e il programma lo indovina con la ricerca binaria (dimezza l'intervallo ogni volta). Ottimo ponte verso gli algoritmi.
- **Punteggio:** assegna più punti a chi indovina in meno tentativi e tieni il record della sessione.
> **COLLEGAMENTO COL RESTO DEL CORSO**  
> La ricerca binaria della sfida a ruoli invertiti (dimezzare lo spazio di ricerca a ogni passo) è la stessa idea di efficienza che rende veloci gli indici dei database e la ricerca tra milioni di vettori (i vector store) alla base del RAG nella Parte 7.

---

## Come eseguire

```bash
python soluzione.py
```

*Nessuna dipendenza esterna: serve solo Python 3.10+.*
