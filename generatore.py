import ollama

def genera_descrizione_gioco(
    titolo: str,
    tipo: str,
    meccaniche: list,
    giocatori: str,
    durata: str,
    pubblico: str,
    dinamica_regole: str,
    
    # PARAMETRI DI GENERAZIONE
    modello: str = 'llama3:8b',
    temp: float = 0.45,         # Bassa temperatura 
    max_tokens: int = 512,      # Lunghezza massima della risposta in token
):
    """
    Genera una descrizione di prodotto strutturata per un gioco da tavolo utilizzando Ollama,
    implementando il Few-Shot Prompting per guidare lo stile e la coerenza.
    """
    
    # --- 1. Preparazione dei Dati ---
    meccaniche_str = ", ".join(meccaniche)
    
    # --- 2. Creazione del Prompt (con Esempio Guida integrato) ---
    # L'esempio serve a istruire il modello sul FORMATO e sul TONO richiesti.
    
    prompt_ai = f"""
Sei un copywriter esperto e appassionato di giochi da tavolo per e-commerce.

**OBIETTIVO:** Genera una descrizione di prodotto convincente per aumentare le vendite.
**FORMATO:** L'output deve usare il grassetto Markdown e consistere ESCLUSIVAMENTE delle quattro sezioni mostrate nell'esempio guida, senza introduzioni o saluti aggiuntivi.

--- INIZIO ESEMPIO GUIDA (Few-Shot) ---
Gioco: Scisma Cosmico
Tono: Epico e Strategico

**Hook Emozionale:** Metti fine alla guerra millenaria. Solo la tua flotta può salvare l'umanità dall'oblio.

**Punti Salienti:**
* Giocatori: 2-5 (Perfetto per gruppi di amici).
* Durata: 90 minuti (Esperienza completa in una sera).
* Meccaniche: Controllo Area, Azioni Asimmetriche, Draft di Dadi.

**Sezione 'Perché lo Adorerai':** Scisma Cosmico trasforma il drafting di dadi in una lotta per la sopravvivenza. Ogni turno, il dado che scegli non solo alimenta le tue azioni, ma nega quell'opzione al tuo avversario. Il cuore del gioco risiede nella tensione costante e nella necessità di anticipare le mosse nemiche, offrendo una rigiocabilità infinita per i veri strateghi.

**Call to Action (CTA):** Prepara la tua strategia! Acquista oggi e riscrivi il destino della Galassia.
--- FINE ESEMPIO GUIDA ---

Ora genera la descrizione per il gioco con i seguenti dettagli:
Tono di Voce Richiesto: {pubblico}.

Dettagli Tecnici del Gioco:
- Titolo: {titolo}
- Tipo: {tipo}
- Meccaniche Principali: {meccaniche_str}
- Numero Giocatori: {giocatori}
- Durata Media: {durata}

DINAMICHE DI GIOCO: {dinamica_regole}

Inizia immediatamente la descrizione del nuovo gioco con il suo Hook Emozionale.
"""
    
    # --- 3. Chiamata all'API Locale di Ollama ---
    print("="*50)
    print(f"Generazione in corso per '{titolo}'...")
    print(f"Modello: {modello} | Temperatura: {temp} | Max Tokens: {max_tokens}")
    print("="*50)

    try:
        response = ollama.chat(
            model=modello,
            messages=[
                {
                    'role': 'user',
                    'content': prompt_ai,
                },
            ],
            stream=False, 
            options={
                'temperature': temp,
                'num_predict': max_tokens 
            }
        )
        
        # Estrae il contenuto
        descrizione_generata = response['message']['content']
        return descrizione_generata
        
    except Exception as e:
        return f"\n--- ERRORE OLLAMA ---\nSi è verificato un errore di comunicazione: {e}.\nVerifica che il servizio Ollama sia attivo in background e che il modello '{modello}' sia installato correttamente."

# --- 4. Esecuzione del Codice (Esempio) ---

if __name__ == "__main__":
    
    # --- PARAMETRI DI INPUT ---
    # Questi sono i dati che l'utente inserirebbe (manualmente o tramite UI)
    gioco_esempio = {
        "titolo": "L'Eredità del Re Drago",
        "tipo": "Fantasy Avventura",
        "meccaniche": ["Lancio Dadi", "Gestione Mano", "Co-operativo"],
        "giocatori": "1-4",
        "durata": "45-60 minuti",
        "pubblico": "Epico e Cinematografico",
        "dinamica_regole": "I giocatori pescano una carta Eroe a inizio turno e devono usare i Dadi Azione comuni per superare le Sfide. Ogni fallimento attiva un malus globale, che costringe il gruppo a collaborare in modo critico."
    }

    # --- CHIAMATA ALLA FUNZIONE ---
    risultato = genera_descrizione_gioco(
        titolo=gioco_esempio["titolo"],
        tipo=gioco_esempio["tipo"],
        meccaniche=gioco_esempio["meccaniche"],
        giocatori=gioco_esempio["giocatori"],
        durata=gioco_esempio["durata"],
        pubblico=gioco_esempio["pubblico"],
        dinamica_regole=gioco_esempio["dinamica_regole"],
        
        # PARAMETRI OPZIONALI DI GENERAZIONE (possono essere modificati per ogni run)
        temp=0.45, 
        max_tokens=400 
    )
    
    print(risultato)