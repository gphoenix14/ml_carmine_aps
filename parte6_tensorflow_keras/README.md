# Parte 6 — TensorFlow e Keras (Deep Learning)

**PROGRAMMA DIDATTICO · ESERCIZI GUIDATI**

**Parte 6**

**TensorFlow / Keras: Deep Learning**

*Cinque esercizi svolti passo dopo passo, dalla A alla Z, con codice commentato e soluzioni complete*

**Da Zero a Machine Learning e LLM con Python**

CyberMagister S.r.l. — Formazione in Cybersecurity, AI/LLM e Sviluppo Software

Modulo Parte 6 — 20 ore d'aula e laboratorio

Indice della raccolta

L'indice si aggiorna automaticamente: in Word fare clic con il tasto destro sulla tabella e scegliere **Aggiorna campo** (oppure selezionarla e premere F9) per ricalcolare i numeri di pagina.

Come usare questa raccolta di esercizi

**A chi è rivolta. **Questa raccolta accompagna la Parte 6 del programma (TensorFlow / Keras: Deep Learning). Contiene cinque esercizi completi pensati per essere svolti dopo aver letto la teoria del modulo, ma è scritta in modo autonomo: ogni concetto necessario viene richiamato al momento giusto, così da poter procedere anche con la sola teoria fresca in mente.

Gli esercizi seguono la filosofia del corso, **learn by doing**, e ricalcano le esercitazioni previste dal programma per la Parte 6, sviluppandole però **dalla A alla Z**: non viene dato nulla per scontato. Per ciascun esercizio si parte dall'obiettivo, si procede con una **procedura numerata** in cui ogni passo è spiegato e accompagnato dal suo frammento di codice, e si chiude con la **soluzione completa** pronta da eseguire, l'output atteso, le cose da osservare, gli errori più comuni e alcune sfide extra.

**Struttura di ogni esercizio**

- **Scheda** iniziale: livello, dataset usato, concetti chiave, prerequisiti e tempo stimato.
- **Obiettivo** e **cosa imparerai**: il senso dell'esercizio in poche righe.
- **Procedura passo dopo passo**: la sequenza numerata da seguire, con spiegazione e codice di ogni passo.
- **Soluzione completa**: tutto il codice in un unico blocco, eseguibile dall'inizio alla fine.
- **Cosa osservare** e **interpretazione**: come leggere i risultati e che cosa devono insegnare.
- **Errori comuni** (riquadro rosso) e **Sfide extra** per chi vuole spingersi oltre.
**Legenda dei livelli**

Come nel resto del corso: **[Base]** verifica un singolo concetto; **[Intermedio]** combina più concetti dello stesso modulo; **[Avanzato]** richiede ragionamento e integrazione; **[Progetto]** integra tutte le competenze in un'applicazione completa di fine modulo.

Preparazione dell'ambiente

Tutti gli esercizi girano su una normale macchina, anche **senza scheda grafica (GPU)**: i modelli sono volutamente piccoli e i dataset leggeri. Una GPU velocizza l'addestramento ma non è richiesta. Lavorare in un **ambiente virtuale** dedicato al progetto (come visto nella Parte 0) resta la buona pratica.

Installare le librerie necessarie nell'ambiente attivo:

```python
pip install tensorflow scikit-learn matplotlib numpy
```
Verificare la versione di TensorFlow: gli esercizi sono pensati per **TensorFlow 2.16 o superiore** (che include Keras 3). Le stesse istruzioni funzionano anche con le versioni 2.x precedenti.

```python
import tensorflow as tf
print(tf.__version__)        # atteso: 2.16 o superiore
```
**Riproducibilità. **Le reti neurali partono da pesi casuali: due esecuzioni danno risultati leggermente diversi. Per rendere gli esempi ripetibili fissiamo il **seme** del generatore casuale all'inizio di ogni script con `tf.random.set_seed(42)` e `numpy.random.seed(42)`. Anche così, piccole variazioni di accuratezza (uno o due punti) tra un'esecuzione e l'altra sono normali e non indicano un errore.

**Dati. **Gli esercizi 1–4 usano dataset **già inclusi** in scikit-learn o in Keras (Breast Cancer, MNIST, Fashion-MNIST): la prima esecuzione scarica automaticamente i pochi MB necessari e li mette in cache. Solo l'esercizio 5 (progetto) scarica un piccolo archivio di immagini (~68 MB) e richiede quindi una connessione a Internet la prima volta.

Promemoria: i concetti della Parte 6 in una pagina

Prima di iniziare, un richiamo compatto dei concetti che metteremo in pratica. Non sostituisce la teoria del modulo, ma serve da mappa di riferimento mentre si svolgono gli esercizi.

*Output:*
```text
Tensori e neuroni. Il tensore generalizza scalari, vettori e matrici a un numero qualsiasi di dimensioni: è l'erede dell'ndarray di NumPy con in più l'accelerazione su GPU. Un neurone calcola una somma pesata degli ingressi, aggiunge un bias e applica una funzione di attivazione non lineare. Senza non linearità, una rete profonda collasserebbe in una semplice trasformazione lineare.
Strati e rete. I neuroni si organizzano in strati (layer); più strati in sequenza formano la rete. Lo strato Dense (o fully-connected) collega ogni ingresso a ogni neurone: è il mattone delle reti su dati tabellari.
Come impara una rete. L'addestramento è un ciclo: la rete produce una previsione (forward pass); una funzione di perdita (loss) misura quanto sbaglia; la backpropagation calcola il contributo di ogni peso all'errore; un ottimizzatore (tipicamente Adam) aggiorna i pesi per ridurre la perdita. Un'epoca è un passaggio completo sui dati; il batch è il gruppo di esempi elaborato a ogni aggiornamento.
```
La tabella seguente è la più utile da tenere sott'occhio: lega il **tipo di problema** alla scelta dell'**ultimo strato**, della **perdita** e della **forma di y**. Sbagliare questa combinazione è l'errore numero uno dei principianti.

> Tipo di problema
*Output:*
```text
Diagnosi e regolarizzazione. Le reti vanno facilmente in overfitting (memorizzano il rumore del training). Si diagnostica leggendo le curve di perdita: se la perdita di validazione risale mentre quella di training continua a scendere, la rete sta memorizzando. Rimedi principali: Dropout (spegne a caso alcuni neuroni in addestramento), early stopping (ferma quando la validazione smette di migliorare), data augmentation (aumenta artificialmente i dati) e più dati reali.
CNN e transfer learning. Le reti convoluzionali (Conv2D + pooling) sfruttano la struttura spaziale delle immagini rilevando pattern locali. Il transfer learning riusa una rete già addestrata su milioni di immagini e la adatta al proprio problema con pochi esempi: l'approccio più efficace quando i dati sono limitati.
```


## Esercizi

1. [Esercizio 1 — Rete densa per classificazione binaria su dati tabellari](esercizio_1_rete_densa_tabellare/)
2. [Esercizio 2 — Riconoscere cifre scritte a mano (MNIST) oltre il 97%](esercizio_2_mnist/)
3. [Esercizio 3 — Diagnosticare e curare l'overfitting con Dropout ed early stopping](esercizio_3_overfitting_dropout/)
4. [Esercizio 4 — CNN su Fashion-MNIST con data augmentation e analisi degli errori](esercizio_4_cnn_fashion_mnist/)
5. [Esercizio 5 (Progetto) — Classificatore di immagini con transfer learning](esercizio_5_transfer_learning/)
