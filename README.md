HEAD
# AI-analysverktyg_GR
=======
## Projektstruktur – AI-analysverktyg_GR

AI-analysverktyg_GR/
│
├── data/              # Här läggs filer som ska analyseras (PDF, Word, Excel)
├── docs/              # Dokumentation
├── notebooks/         # För AI-tester 
├── src/               # All programlogik och Streamlit-kod
│ ├── main.py          # Huvudfilen – appen körs härifrån
│ └── utils.py         # Hjälpfunktioner för att läsa filer och analysera text
├── README.md          # Projektbeskrivning
└── requirements.txt   # Alla Python-paket


## Körning i terminalen

streamlit run src/main.py

