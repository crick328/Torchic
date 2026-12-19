# Come funziona Autocast in PyTorch (in teoria)
E' un meccanismo che casta gli *input* delle funzioni safe in float16.
Quando una funzione safe e' incontrata ed autocast e' attivo, l'engine
chiama direttamente *la stessa funzione in versione autocast*, che potrebbe
tranquillamente essere uguale identica alla versione normale, ma con qualche if
aggiuntivo per castare gli specifici args papabili.
Agiscono cosi' perche' il loro approccio *non richiede iterazioni o verifiche
di condizioni*: visto che ogni funzione contiene i suoi if, sai gia' quali
args controllare.
I parametri della rete rimangono sempre in float32, infatti anche il gradiente viene riportato
in float32 prima dell'aggiornamento.


# Come funziona il MIO autocast
Qualsiasi funzione puo' essere decorata con @autocast_operation. Le funzioni
con questo decoratore saranno analizzate all'avvio della libreria con
"is_safe_in_float16" e messe in white/gray/blacklist di conseguenza.
Non succede nient'altro, quindi nessun overhead senza AMP.

Quando si entra nel context manager di autocast, alcune funzioni vengono
temporaneamente sostituite con una loro versione gia' wrappata su
misura. In questo modo l'overhead e' minimo. A seconda della classificazione
della funzione, il wrap casta gli input a float16 o 32.
I parametri originiali dei modelli non vengono toccati e il gradiente viene
accumulato in float32 (perche' ricevono il gradiente tramite toCopyBackward,
che glielo casta in fp32 prima di passarglielo) ed e' una cosa voluta.
Se la AMP cache e' attiva, la copia in float16 viene inserita in modo da non dover
ricastare lo stesso identico tensore ad ogni forward (amp_cache)

E' stato difficile da impostare bene... Questa e' la soluzione migliore
che ho trovato per non avere overhead ad AMP spento, per non dover decorare
tutte le funzioni e per mantenere la sicurezza (niente eval())


# Come scrivere una funzione che vuole sfruttare autocast
Ci sono due strade: implementare una funzione tramite i ._data, oppure usando i miei tensori (senza autograd se ho backward ad hoc).

Nel primo caso, l'intera funzione deve essere wrappata da autocast (pensa a Softmax).
Nel secondo, il casting si applica a livello granulare e wrappare esternamente non serve a nulla (anzi, e' un danno). D'altronde, l'idea era che le primitive rispettavano AMP e in caso tutto cio' che ci creavi sopra si adattava.

Tieni conto che per ora, da come e' strutturata la backward, il tipo di uscita
del forward dettera' anche il dtype della rispettiva backward function perche'
fai matchare grad_x al dtype di parent_x! 