# Esercizio 3 — Registro voti della classe

> Voce
> **OBIETTIVO**  
> Costruiremo un piccolo registro elettronico: per ogni studente conserviamo la lista dei voti, poi calcoliamo la media di ciascuno, la media della classe, chi è promosso e una classifica per merito. È l'esercizio in cui le comprehensions mostrano tutta la loro eleganza.

## Cosa costruiamo

*Output del programma finito*

*Output:*
```text
Anna   media 28.50
Luca   media 21.00
Marco  media 29.00
Sara   media 23.00
Media di classe: 25.38
Promossi (>=24): ['Anna', 'Marco']
A rischio (<24): ['Luca', 'Sara']
Classifica:
  1. Marco (29.00)
  2. Anna (28.50)
  3. Sara (23.00)
  4. Luca (21.00)
```

## Analisi: scomponiamo il problema

- **Modellare** i dati: a ogni nome associamo la sua lista di voti.
- Una **funzione** che calcola la media di una lista di voti (gestendo la lista vuota).
- Le **medie per studente** con una *dict comprehension*.
- La **media di classe** a partire dalle medie individuali.
- **Promossi** e **a rischio** con *list comprehension* filtrate.
- La **classifica** con `sorted`, `lambda` ed `enumerate`.

## Costruzione passo per passo

### Passo 1 — Modellare i dati con un dizionario

La struttura naturale è un **dizionario** `nome -> lista di voti`. La chiave (il nome) dà accesso immediato ai voti di quello studente; il valore è una **lista**, perché i voti sono ordinati e possono ripetersi.

```python
registro = {
    "Anna":  [28, 30, 26, 30],
    "Luca":  [18, 24, 21],
    "Marco": [30, 30, 30, 28, 27],
    "Sara":  [22, 17, 25, 28],
}
print(registro["Marco"])   # [30, 30, 30, 28, 27]
print(len(registro), "studenti")
```
*Output:*
```text
[30, 30, 30, 28, 27]
4 studenti
```

### Passo 2 — La funzione media

La media è `somma / numero di elementi`. Usiamo le funzioni predefinite `sum()` e `len()`. Attenzione al caso limite: una lista **vuota** causerebbe una divisione per zero, quindi la gestiamo con un'espressione condizionale.

```python
def media(voti):
    """Media aritmetica; 0.0 se la lista e' vuota."""
    return sum(voti) / len(voti) if voti else 0.0

print(media([28, 30, 26, 30]))   # 28.5
print(media([]))                 # 0.0
```
*Output:*
```text
28.5
0.0
```
`sum(voti) / len(voti) if voti else 0.0` è un'*espressione condizionale* (operatore ternario): vale la prima parte se `voti` è non vuota, altrimenti `0.0`. Ricorda che una lista vuota è considerata *falsa* in un contesto booleano, quindi `if voti` significa «se la lista contiene almeno un elemento».

### Passo 3 — Le medie per studente: dict comprehension

Ora la prima **comprehension**. Vogliamo costruire un nuovo dizionario `nome -> media`. La *dict comprehension* lo esprime in una riga: «per ogni coppia `(nome, voti)` nel registro, crea la coppia `nome: media(voti)`». È la traduzione diretta di un ciclo, ma più concisa e leggibile.

```python
# Versione con ciclo esplicito (per capire):
medie = {}
for nome, voti in registro.items():
    medie[nome] = media(voti)

# Stessa cosa, con una dict comprehension:
medie = {nome: media(voti) for nome, voti in registro.items()}
print(medie)
```
*Output:*
```text
{'Anna': 28.5, 'Luca': 21.0, 'Marco': 29.0, 'Sara': 23.0}
```
> **NOTA**  
> registro.items() produce le coppie (chiave, valore). Le tre forme di comprehension condividono la sintassi: lista [espr for x in seq], insieme {espr for x in seq}, dizionario {chiave: valore for x in seq}. Cambia solo cosa metti davanti al for.

### Passo 4 — La media di classe

La media della classe è la media delle medie individuali. I valori del dizionario si ottengono con `.values()`.

```python
media_classe = sum(medie.values()) / len(medie)
print(f"Media di classe: {media_classe:.2f}")
```
*Output:*
```text
Media di classe: 25.38
```
Nell'f-string, `{media_classe:.2f}` formatta il numero con **due cifre decimali**. La sintassi `:.2f` è un *format specifier*: `.2` = due decimali, `f` = notazione a virgola fissa.

### Passo 5 — Promossi e studenti a rischio: list comprehension con filtro

Una comprehension può includere un **filtro** con `if`. Costruiamo la lista dei soli nomi la cui media raggiunge la sufficienza (qui fissata a 24), e specularmente quella di chi è sotto.

```python
promossi  = [nome for nome, m in medie.items() if m >= 24]
a_rischio = [nome for nome, m in medie.items() if m < 24]
print("Promossi (>=24):", promossi)
print("A rischio (<24):", a_rischio)
```
*Output:*
```text
Promossi (>=24): ['Anna', 'Marco']
A rischio (<24): ['Luca', 'Sara']
```
Si legge quasi come una frase in inglese: *prendi il nome, per ogni (nome, media), se la media è ≥ 24*. La parte `if` **filtra**: tiene solo gli elementi che soddisfano la condizione.

### Passo 6 — La classifica: sorted, lambda ed enumerate

Per ordinare gli studenti dal migliore al peggiore usiamo `sorted()` sulle coppie `(nome, media)`, indicando con `key` che il criterio è la media. La funzione `lambda` definisce *al volo* una piccola funzione anonima: `lambda kv: kv[1]` significa «dato il pari `kv`, usa il suo secondo elemento (la media)». `enumerate(..., start=1)` ci dà la posizione in classifica.

```python
classifica = sorted(medie.items(), key=lambda kv: kv[1], reverse=True)

print("Classifica:")
for posizione, (nome, m) in enumerate(classifica, start=1):
    print(f"  {posizione}. {nome} ({m:.2f})")
```
*Output:*
```text
Classifica:
  1. Marco (29.00)
  2. Anna (28.50)
  3. Sara (23.00)
  4. Luca (21.00)
```
Tre strumenti nuovi in tre righe: `sorted` ordina senza modificare l'originale; `lambda` definisce il criterio inline; `enumerate` numera gli elementi durante il ciclo, evitando di gestire a mano un contatore. Nota anche lo *spacchettamento* `(nome, m)`: ogni elemento è una coppia, e la decomponiamo in due variabili nel `for`.

## Programma completo

```python
def media(voti):
    """Media aritmetica; 0.0 se la lista e' vuota."""
    return sum(voti) / len(voti) if voti else 0.0

def stampa_report(registro, soglia=24):
    medie = {nome: media(voti) for nome, voti in registro.items()}

    for nome, m in medie.items():
        print(f"{nome:6} media {m:5.2f}")

    media_classe = sum(medie.values()) / len(medie)
    print(f"Media di classe: {media_classe:.2f}")

    promossi  = [nome for nome, m in medie.items() if m >= soglia]
    a_rischio = [nome for nome, m in medie.items() if m < soglia]
    print(f"Promossi (>={soglia}):", promossi)
    print(f"A rischio (<{soglia}):", a_rischio)

    classifica = sorted(medie.items(), key=lambda kv: kv[1], reverse=True)
    print("Classifica:")
    for posizione, (nome, m) in enumerate(classifica, start=1):
        print(f"  {posizione}. {nome} ({m:.2f})")

if __name__ == "__main__":
    registro = {
        "Anna":  [28, 30, 26, 30],
        "Luca":  [18, 24, 21],
        "Marco": [30, 30, 30, 28, 27],
        "Sara":  [22, 17, 25, 28],
    }
    stampa_report(registro)
```
Abbiamo reso la soglia un **parametro con valore di default** (`soglia=24`): puoi chiamare `stampa_report(registro)` oppure `stampa_report(registro, soglia=26)` per alzare l'asticella, senza toccare la funzione. Nell'allineamento `{nome:6}` il `6` riserva sei caratteri al nome, incolonnando l'output.

> **ERRORI COMUNI DA EVITARE**  
> Divisione per zero. Una lista di voti vuota fa esplodere sum/len: la media la gestisce restituendo 0.0.  
> `lambda` con l'indice sbagliato. Su una coppia (nome, media), kv[0] è il nome e kv[1] la media. Ordinare per kv[0] darebbe l'ordine alfabetico, non per merito.  
> Confondere `.keys()`, `.values()`, `.items()`. Per coppie nome-media serve .items(); .values() dà solo i numeri, .keys() solo i nomi.  
> Aspettarsi che `sorted` modifichi il dizionario. sorted restituisce una nuova lista ordinata; l'originale resta com'è.

## Varianti e sfide

- **Voto massimo e minimo** per ogni studente con `max()` e `min()`, accanto alla media.
- **Costruire il registro da due liste** (nomi e medie) con `dict(zip(nomi, medie))`: ottima palestra per `zip`.
- **Mediana** invece della media (ordina i voti e prendi il centrale): più robusta agli estremi.
- **Esportare il report** su file di testo o JSON — anticipo dell'Esercizio 4.
> **COLLEGAMENTO COL RESTO DEL CORSO**  
> Calcolare medie, filtrare e ordinare righe è il pane quotidiano dell'analisi dati. In Pandas (Parte 3) questo intero esercizio diventa poche chiamate (df.mean(), df[df.media >= 24], sort_values), ma il ragionamento è identico a quello che hai appena codificato a mano.

---

## Come eseguire

```bash
python soluzione.py
```

*Nessuna dipendenza esterna: serve solo Python 3.10+.*
