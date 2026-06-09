from dotenv import load_dotenv

load_dotenv()

import os
import re
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from sentence_transformers import SentenceTransformer

# -------------------------------------------------
# Konfiguration
# -------------------------------------------------
DB_PATH = os.getenv("DB_PATH", "db/index.sqlite")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/LaBSE")
CHUNK_MAX_TOKENS = int(os.getenv("CHUNK_MAX_TOKENS", "300"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
TOP_K_DEFAULT = int(os.getenv("TOP_K", "8"))

CHAT_URL = os.getenv("CHAT_URL")
MODEL_NAME = os.getenv("LLM_MODEL")
LLM_API_KEY = os.getenv("LLM_API_KEY")

SNIPPET_MAX_LEN = 900


# -------------------------------------------------
# Databas
# -------------------------------------------------
# Skapar databasanslutning och ser till att mappen finns.
def get_db() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


# Hämtar dokumentets riktiga filnamn från databasen.
def get_doc_name(doc_id: str) -> str:
    conn = get_db()
    row = conn.execute(
        "SELECT original_name FROM documents WHERE doc_id=?",
        (doc_id,),
    ).fetchone()
    conn.close()
    return row[0] if row else doc_id


# Säkerställer att embeddings-tabellen finns innan lagring/sökning.
def init_embeddings_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS embeddings (
            doc_id   TEXT,
            page_no  INTEGER,
            chunk_no INTEGER,
            text     TEXT,
            vector   BLOB,
            PRIMARY KEY (doc_id, page_no, chunk_no)
        )
        """
    )
    conn.commit()


# -------------------------------------------------
# Chunking / embeddings
# -------------------------------------------------
# Delar upp text i överlappande chunkar för embedding och sökning.
def chunk_text(
    text: str,
    max_tokens: int = CHUNK_MAX_TOKENS,
    overlap: int = CHUNK_OVERLAP,
) -> List[str]:
    if not text or not text.strip():
        return []

    words = text.split()
    chunks: List[str] = []
    step = max(1, max_tokens - overlap)

    for i in range(0, len(words), step):
        chunk_words = words[i : i + max_tokens]
        if chunk_words:
            chunks.append(" ".join(chunk_words))

    return chunks


# Laddar embedding-modellen en gång och återanvänder den.
def _get_embedder() -> SentenceTransformer:
    if not hasattr(_get_embedder, "_model"):
        _get_embedder._model = SentenceTransformer(EMBEDDING_MODEL)
    return _get_embedder._model


# Skapar normaliserade embeddings för en lista av texter.
def embed_texts(texts: List[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)

    model = _get_embedder()
    embeddings = model.encode(
        texts,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    return np.asarray(embeddings, dtype=np.float32)


# Sparar embeddings per chunk i databasen.
def store_embeddings(
    conn: sqlite3.Connection,
    doc_id: str,
    page_no: int,
    chunks: List[str],
    embeddings: np.ndarray,
) -> None:
    embeddings = np.asarray(embeddings, dtype=np.float32)

    for chunk_no, (chunk_text_value, emb) in enumerate(
        zip(chunks, embeddings), start=1
    ):
        conn.execute(
            """
            INSERT OR REPLACE INTO embeddings(doc_id, page_no, chunk_no, text, vector)
            VALUES (?, ?, ?, ?, ?)
            """,
            (doc_id, page_no, chunk_no, chunk_text_value, emb.tobytes()),
        )

    conn.commit()


# Bearbetar en uppsättning textsidor och sparar embeddings.
def _process_rows_for_doc(
    conn: sqlite3.Connection,
    doc_id: str,
    rows: List[Tuple[int, str]],
) -> None:
    for page_no, text in rows:
        if not text or not text.strip():
            continue

        chunks = chunk_text(text)
        if not chunks:
            continue

        embeddings = embed_texts(chunks)
        store_embeddings(conn, doc_id, int(page_no), chunks, embeddings)


# Skapar embeddings för alla dokument i databasen.
def process_all_documents() -> None:
    conn = get_db()
    init_embeddings_table(conn)

    docs = conn.execute("SELECT doc_id FROM documents").fetchall()

    for (doc_id,) in docs:
        rows = conn.execute(
            "SELECT page_no, text FROM pages WHERE doc_id=? ORDER BY page_no",
            (doc_id,),
        ).fetchall()
        _process_rows_for_doc(conn, doc_id, rows)

    conn.close()


# Skapar embeddings bara för ett specifikt dokument.
def process_document(doc_id: str) -> None:
    conn = get_db()
    init_embeddings_table(conn)

    rows = conn.execute(
        "SELECT page_no, text FROM pages WHERE doc_id=? ORDER BY page_no",
        (doc_id,),
    ).fetchall()

    _process_rows_for_doc(conn, doc_id, rows)
    conn.close()


# Hämtar embeddings från databasen, för ett dokument eller alla.
def _load_embeddings(doc_id: Optional[str] = None) -> List[Tuple[Any, ...]]:
    conn = get_db()

    if doc_id is None:
        rows = conn.execute(
            "SELECT doc_id, page_no, chunk_no, text, vector FROM embeddings"
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT doc_id, page_no, chunk_no, text, vector
            FROM embeddings
            WHERE doc_id=?
            """,
            (doc_id,),
        ).fetchall()

    conn.close()
    return rows


# Söker semantiskt bland embeddings och returnerar toppträffar.
def search_embeddings(
    query: str,
    top_k: int = TOP_K_DEFAULT,
    doc_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    rows = _load_embeddings(doc_id)
    if not rows:
        return []

    query_embedding = embed_texts([query])[0]
    scored_hits: List[Dict[str, Any]] = []

    for doc_id_row, page_no, chunk_no, text, vector_bytes in rows:
        vector = np.frombuffer(vector_bytes, dtype=np.float32)
        score = float(np.dot(query_embedding, vector))
        scored_hits.append(
            {
                "doc_id": doc_id_row,
                "page_no": int(page_no),
                "chunk_no": int(chunk_no),
                "text": text,
                "score": score,
            }
        )

    scored_hits.sort(key=lambda item: item["score"], reverse=True)
    return scored_hits[:top_k]


# -------------------------------------------------
# Hjälpfunktioner för kontext och output
# -------------------------------------------------
# Kortar textutdrag så prompten inte blir onödigt stor.
def _trim_snippet(text: str, max_len: int = SNIPPET_MAX_LEN) -> str:
    snippet = (text or "").strip().replace("\n", " ")
    return snippet if len(snippet) <= max_len else snippet[:max_len].rstrip() + "…"


# Bygger ett textblock av hittade utdrag till prompten.
def _build_context_from_hits(hits: List[Dict[str, Any]], label: str) -> str:
    if not hits:
        return f"Inga relevanta utdrag hittades för {label}."

    lines = []
    for hit in hits:
        snippet = _trim_snippet(hit["text"])
        doc_name = get_doc_name(hit["doc_id"])
        lines.append(
            f"[{label} | dokument {doc_name} | sida {hit['page_no']} | score {hit['score']:.3f}] {snippet}"
        )
    return "\n".join(lines)


# Städar bort tydligt avhuggen output längst ner i svaret.
def _clean_llm_output(text: str) -> str:
    if not text:
        return text

    cleaned = text.strip()

    if cleaned.count("**") % 2 != 0:
        cleaned += "**"

    lines = cleaned.splitlines()

    def _looks_incomplete(line: str) -> bool:
        s = line.strip()
        if not s:
            return False

        if s.endswith((".", "!", "?", ":", "…")):
            return False

        if s.startswith("#"):
            return True

        if s.startswith(("-", "*", "•")):
            return True

        if "|" in s:
            if not s.endswith("|"):
                return True
            parts = [p.strip() for p in s.split("|") if p.strip()]
            return len(parts) < 2

        return len(s) < 85

    while lines:
        last = lines[-1].strip()
        if not last:
            lines.pop()
            continue
        if _looks_incomplete(last):
            lines.pop()
            continue
        break

    while lines and not lines[-1].strip():
        lines.pop()

    cleaned = "\n".join(lines).strip()

    if cleaned.count("**") % 2 != 0:
        cleaned += "**"

    return cleaned


# Hämtar och sorterar träffar från ett eller flera dokument.
def _collect_hits(
    query: str,
    top_k: int,
    doc_id: Optional[str] = None,
    doc_ids: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    all_hits: List[Dict[str, Any]] = []

    if doc_ids:
        for current_doc_id in doc_ids:
            all_hits.extend(
                search_embeddings(query, top_k=top_k, doc_id=current_doc_id)
            )
    else:
        all_hits = search_embeddings(query, top_k=top_k, doc_id=doc_id)

    all_hits.sort(key=lambda hit: hit["score"], reverse=True)
    return all_hits[:top_k]


# -------------------------------------------------
# LLM
# -------------------------------------------------
# Anropar språkmodellen med låg temperatur och utan hård max_tokens-gräns.
def call_llm(prompt: str) -> str:
    if not CHAT_URL:
        return "[Fel: CHAT_URL saknas i .env]"
    if not MODEL_NAME:
        return "[Fel: LLM_MODEL saknas i .env]"

    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
    }

    headers = {"Content-Type": "application/json"}
    if LLM_API_KEY:
        headers["Authorization"] = f"Bearer {LLM_API_KEY}"

    try:
        response = requests.post(CHAT_URL, json=payload, headers=headers, timeout=45)

        if response.status_code != 200:
            return f"[LLM HTTP {response.status_code}] {response.text[:800]}"

        data = response.json()
        content = (
            data.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
            .strip()
        )
        return _clean_llm_output(content)

    except Exception as exc:
        return f"[Fel vid API-anrop: {type(exc).__name__}: {exc}]"


# -------------------------------------------------
# Analysprofiler
# -------------------------------------------------
ANALYSIS_PROFILES: Dict[str, Dict[str, str]] = {
    "🧾 Sammanfattning": {
        "search_query": (
            "sammanfattning syfte mål bakgrund beslut ansvar omfattning innehåll "
            "slutsats resultat huvudpunkter"
        ),
        "system": (
            "Du är en tydlig analytiker som skriver informativt, sakligt och välstrukturerat. "
            "Du ska ge en användbar överblick av dokumentets innehåll."
        ),
        "task": (
            "Sammanfatta dokumentet på ett tydligt och användbart sätt. "
            "Lyft fram syfte, huvudinnehåll, viktiga slutsatser och det som verkar mest betydelsefullt."
        ),
        "format": """\
## Snabböversikt
- Dokumentets huvudtema
- Viktigaste observation
- Vad som bör följas upp

## 1. Övergripande sammanfattning
## 2. Dokumentets syfte och innehåll
## 3. Viktigaste observationer
## 4. Det som sticker ut mest
## 5. Slutsatser
## 6. Saknas/oklart

### Det viktigaste i korthet
- Punkt 1
- Punkt 2
- Punkt 3""",
    },
    "🔑 Nyckelpunkter": {
        "search_query": (
            "viktigt central huvudpunkt slutsats rekommendation krav behov prioritering "
            "avgörande betydelsefullt"
        ),
        "system": (
            "Du är en analytiker som tar fram det viktigaste för en beslutsfattare. "
            "Du ska prioritera det mest centrala och skriva tydligt."
        ),
        "task": (
            "Identifiera dokumentets viktigaste nyckelpunkter. "
            "Ta fram det som är mest relevant att känna till snabbt, utan onödiga detaljer."
        ),
        "format": """\
## Snabböversikt
- Huvudfokus
- Mest kritiska punkt
- Behöver följas upp: Ja/Nej med kort motivering

## 1. Viktigaste punkterna
## 2. Vad som sticker ut mest
## 3. Eventuella kritiska frågor
## 4. Slutsats för läsaren
## 5. Saknas/oklart

### Det viktigaste i korthet
- Punkt 1
- Punkt 2
- Punkt 3""",
    },
    "📊 Ekonomi och resurser": {
        "search_query": (
            "ekonomi budget kostnad kostnader intäkt intäkter belopp resurser "
            "finansiering investering personalresurser effektivitet underskott överskott "
            "avvikelse resultat prognos"
        ),
        "system": (
            "Du är en senior analytiker inom ekonomi och resursstyrning. "
            "Du ska skriva en tydlig och beslutsinriktad analys."
        ),
        "task": (
            "Analysera dokumentets ekonomi och resurser. "
            "Identifiera kostnader, intäkter, finansiering, resurser, avvikelser, effektivitet, "
            "resursbehov och eventuella ekonomiska risker."
        ),
        "format": """\
## Snabböversikt
- Ekonomiskt huvudfokus
- Viktigaste siffra eller observation
- Område med störst uppföljningsbehov

## 1. Samlad bedömning
## 2. Kostnader och resursanvändning
## 3. Intäkter, finansiering eller budget
## 4. Avvikelser och förändringar
## 5. Det som sticker ut mest
## 6. Risker eller resursutmaningar
## 7. Slutsatser och rekommendationer
## 8. Saknas/oklart

| Område | Observation | Bedömning |""",
    },
    "🔢 Siffror, nyckeltal och trender": {
        "search_query": (
            "siffror statistik nyckeltal trend trender procent antal ökning minskning "
            "förändring utveckling jämförelse utfall mätetal"
        ),
        "system": (
            "Du är en analytiker med fokus på statistik, siffror och mätbara resultat. "
            "Du ska vara tydlig, konkret och strukturerad."
        ),
        "task": (
            "Extrahera och analysera viktiga siffror, nyckeltal och trender i dokumentet. "
            "Lyft fram förändringar, jämförelser, procenttal, antal och sådant som verkar särskilt viktigt."
        ),
        "format": """\
## Snabböversikt
- Viktigaste siffra/nyckeltal
- Mest tydliga trend
- Område att följa upp

## 1. Samlad bedömning av siffror och utveckling
## 2. Viktiga nyckeltal och siffror
## 3. Trender och förändringar
## 4. Det som sticker ut mest
## 5. Möjliga tolkningar utifrån underlaget
## 6. Saknas/oklart

| Nyckeltal / område | Observation | Trend / bedömning |""",
    },
    "🎯 Mål, uppdrag och uppföljning": {
        "search_query": (
            "mål uppdrag uppföljning ansvar genomförande resultat effekt aktivitet "
            "planering leverans åtagande prioritering indikator"
        ),
        "system": (
            "Du är en verksamhetsanalytiker inom offentlig sektor. "
            "Du ska identifiera mål, uppdrag, ansvar och hur dessa följs upp."
        ),
        "task": (
            "Analysera mål, uppdrag och uppföljning i dokumentet. "
            "Beskriv vad som ska uppnås, vem som verkar ansvara, hur det följs upp "
            "och om det framgår något om resultat eller genomförande."
        ),
        "format": """\
## Snabböversikt
- Viktigaste mål eller uppdrag
- Tydligaste ansvarspunkt
- Största uppföljningsfråga

## 1. Samlad bedömning
## 2. Identifierade mål
## 3. Uppdrag och ansvar
## 4. Uppföljning och resultat
## 5. Det som sticker ut mest
## 6. Brister eller oklarheter i genomförande
## 7. Slutsatser
## 8. Saknas/oklart""",
    },
    "⚠️ Risker och utmaningar": {
        "search_query": (
            "risk risker problem utmaning utmaningar hinder brist osäkerhet avvikelse "
            "konsekvens beroende svaghet hot"
        ),
        "system": (
            "Du är en riskanalytiker. "
            "Du ska tydligt identifiera risker, utmaningar och osäkerheter i dokumentet."
        ),
        "task": (
            "Identifiera risker, problem, utmaningar, beroenden och osäkerheter i dokumentet. "
            "Beskriv även möjliga konsekvenser om det framgår i underlaget."
        ),
        "format": """\
## Snabböversikt
- Mest betydande risk
- Område med störst osäkerhet
- Vad som bör följas upp först

## 1. Samlad riskbedömning
## 2. Identifierade risker och utmaningar
## 3. Möjliga konsekvenser
## 4. Beroenden eller svagheter
## 5. Det som sticker ut mest
## 6. Eventuella åtgärdsbehov
## 7. Saknas/oklart

| Risk / område | Observation | Möjlig konsekvens | Bedömning |""",
    },
}


# -------------------------------------------------
# Promptbyggare
# -------------------------------------------------
# Gemensamma instruktioner för att hålla output kompakt och tydlig.
def _compact_output_rules() -> str:
    return """
- Använd endast information från kontexten.
- Var konkret, tydlig och saklig.
- Gissa inte.
- Skriv på svenska.
- Ta med siffror, belopp, datum, procentsatser och avvikelser när de finns.
- Om något saknas i underlaget, skriv det tydligt.
- Skriv kompakt och undvik upprepningar.
- Prioritera det viktigaste framför detaljnivå.
- Håll varje huvudsektion kort: max 2 korta stycken eller 3–5 punkter.
- Gör rapporten användbar men relativt kort, ungefär 500–900 ord totalt om underlaget tillåter.
- Fyll alla huvudrubriker kortfattat istället för att skriva långt på några få.
- Avsluta med kompletta meningar.
- Skriv aldrig en ofullständig punkt, rad eller tabellrad.
""".strip()


# Bygger prompt för analysprofil med tydlig längdstyrning.
def _build_analysis_prompt(profile_name: str, context: str) -> str:
    profile = ANALYSIS_PROFILES[profile_name]
    return f"""
{profile["system"]}

UPPGIFT:
{profile["task"]}

VIKTIGA INSTRUKTIONER:
{_compact_output_rules()}

KONTEXT (utdrag från dokument):
{context}

LEVERANSFORMAT:
{profile["format"]}

SVAR:
""".strip()


# Bygger prompt för samlad analys av flera dokument som ett gemensamt underlag.
def _build_merged_analysis_prompt(profile_name: str, context: str) -> str:
    profile = ANALYSIS_PROFILES[profile_name]
    return f"""
{profile["system"]}

UPPGIFT:
Analysera flera dokument som ett gemensamt underlag utifrån profilen nedan.
Skriv en samlad analys som beskriver helhetsbilden i materialet, inte en separat analys per dokument och inte en jämförelse mellan dokumenten.

PROFIL:
{profile["task"]}

VIKTIGA INSTRUKTIONER:
{_compact_output_rules()}
- Behandla alla utdrag som delar av ett gemensamt underlag.
- Fokusera på återkommande teman, helhetsbild, centrala slutsatser och viktiga observationer.
- Jämför inte dokumenten med varandra, om det inte krävs kort för att förtydliga helheten.
- När du hänvisar till dokument, använd dokumentens filnamn och aldrig interna id-värden eller tekniska teckensträngar.

KONTEXT (utdrag från flera dokument):
{context}

LEVERANSFORMAT:
{profile["format"]}

SVAR:
""".strip()


# Bygger prompt för fri fråga mot dokumentkontext.
def _build_question_prompt(query: str, context: str) -> str:
    return f"""
Du är en hjälpsam assistent som svarar endast utifrån kontexten.

INSTRUKTIONER:
- Använd endast information från kontexten.
- Var tydlig, konkret och saklig.
- Gissa inte.
- Skriv på svenska.
- Svara kort och användbart.
- Undvik upprepningar.
- Om något inte framgår, säg det tydligt.
- Håll svaret kompakt, normalt högst 6–10 korta punkter eller 3–6 korta stycken.
- Avsluta med kompletta meningar.
- Skriv aldrig en ofullständig punkt eller rad.
- När du hänvisar till ett dokument, använd dokumentets filnamn och aldrig interna id-värden eller tekniska teckensträngar.

KONTEXT (utdrag från dokument):
{context}

FRÅGA:
{query}

SVAR:
""".strip()


# Bygger prompt för jämförelse mellan två dokument.
def _build_compare_prompt(
    profile_name: str,
    context_a: str,
    context_b: str,
) -> str:
    profile = ANALYSIS_PROFILES[profile_name]

    return f"""
{profile["system"]}

UPPGIFT:
Du ska skriva en tydlig, strukturerad och kompakt jämförelserapport mellan två dokument utifrån profilen "{profile_name}".

VIKTIGA INSTRUKTIONER:
- Använd endast information som finns i kontexten.
- Jämför konkret och sakligt.
- Gissa inte.
- Skriv på svenska.
- Lyft fram siffror, belopp, procentsatser, datum, risker och skillnader när de finns.
- Om information saknas i något dokument, skriv det tydligt.
- Om båda dokumenten innehåller liknande uppgifter, jämför dem direkt.
- Håll rapporten kompakt och undvik upprepningar.
- Prioritera de viktigaste likheterna och skillnaderna.
- Håll varje sektion kort: max 1–2 korta stycken eller 3–5 punkter.
- Hela jämförelsen ska vara relativt kort och användbar, inte en lång rapport.
- Fyll alla huvudrubriker kortfattat istället för att skriva långt på några få.
- Avsluta alltid med kompletta meningar och kompletta sektioner.
- Skriv aldrig en ofullständig punkt, rad eller tabellrad.
- Använd dokumentens filnamn och aldrig interna id-värden eller tekniska teckensträngar.

DOKUMENT A:
{context_a}

DOKUMENT B:
{context_b}

LEVERANSFORMAT:
# Jämförelserapport – {profile_name}

## Snabböversikt
- Huvudskillnad mellan dokumenten
- Viktigaste likhet
- Område som bör följas upp vidare

## Samlad bedömning
Kort övergripande jämförelse.

## Viktiga likheter
Kort lista eller kort stycke.

## Viktiga skillnader
Kort lista eller kort stycke.

## Detaljerad jämförelse per område
Bryt ned jämförelsen i relevanta delområden utifrån vald profil.

## Det som sticker ut mest
Lyft fram det mest anmärkningsvärda.

## Tabellöversikt
Skapa gärna en kort markdown-tabell:
| Område | Dokument A | Dokument B | Bedömning |

## Risker, konsekvenser eller utmaningar
Kort och konkret.

## Slutsatser
Ge konkreta slutsatser för läsaren.

## Saknas/oklart
Lista vad som inte framgår tydligt.

### Det viktigaste i korthet
- Punkt 1
- Punkt 2
- Punkt 3

SVAR:
""".strip()


# Bygger prompt för jämförelse mellan flera dokument.
def _build_multi_compare_prompt(
    profile_name: str,
    contexts: List[Tuple[str, str]],
) -> str:
    profile = ANALYSIS_PROFILES[profile_name]

    documents_block = []
    for index, (doc_label, context) in enumerate(contexts, start=1):
        documents_block.append(
            f"""
DOKUMENT {index} – {doc_label}:
{context}
""".strip()
        )

    documents_text = "\n\n".join(documents_block)

    return f"""
{profile["system"]}

UPPGIFT:
Du ska skriva en tydlig, strukturerad och kompakt jämförelserapport mellan flera dokument utifrån profilen "{profile_name}".

VIKTIGA INSTRUKTIONER:
- Använd endast information som finns i kontexten.
- Jämför konkret och sakligt.
- Gissa inte.
- Skriv på svenska.
- Lyft fram siffror, belopp, procentsatser, datum, risker och skillnader när de finns.
- Om information saknas i något dokument, skriv det tydligt.
- Jämför likheter och skillnader mellan dokumenten på ett överskådligt sätt.
- Håll rapporten kompakt och undvik upprepningar.
- Prioritera det mest relevanta för läsaren.
- Håll varje sektion kort: max 1–2 korta stycken eller 3–5 punkter.
- Hela jämförelsen ska vara relativt kort och användbar, inte en lång rapport.
- Fyll alla huvudrubriker kortfattat istället för att skriva långt på några få.
- Avsluta alltid med kompletta meningar och kompletta sektioner.
- Skriv aldrig en ofullständig punkt, rad eller tabellrad.
- Använd dokumentens filnamn och aldrig interna id-värden eller tekniska teckensträngar.

DOKUMENTUNDERLAG:
{documents_text}

LEVERANSFORMAT:
# Jämförelserapport – {profile_name}

## Snabböversikt
- Största övergripande skillnad
- Viktigaste gemensamma nämnare
- Område som bör följas upp vidare

## Samlad bedömning
Kort övergripande jämförelse av dokumenten.

## Viktiga likheter
Kort lista eller kort stycke.

## Viktiga skillnader
Kort lista eller kort stycke.

## Jämförelse per dokument
Beskriv kort vad som utmärker varje dokument i relation till de andra.

## Jämförelse per område
Bryt ned jämförelsen i relevanta delområden utifrån vald profil.

## Det som sticker ut mest
Lyft fram det mest anmärkningsvärda.

## Tabellöversikt
Skapa gärna en kort markdown-tabell:
| Område | Dokument 1 | Dokument 2 | Övriga dokument | Bedömning |

## Risker, konsekvenser eller utmaningar
Kort och konkret.

## Slutsatser
Ge konkreta slutsatser för läsaren.

## Saknas/oklart
Lista vad som inte framgår tydligt.

### Det viktigaste i korthet
- Punkt 1
- Punkt 2
- Punkt 3

SVAR:
""".strip()


# -------------------------------------------------
# Publika analysfunktioner
# -------------------------------------------------
# Kör en färdig analysprofil mot ett eller flera dokument.
def analyze_document(
    profile_name: str,
    doc_ids: Optional[List[str]] = None,
    top_k: int = TOP_K_DEFAULT,
) -> Tuple[str, List[Dict[str, Any]]]:
    if profile_name not in ANALYSIS_PROFILES:
        return f"[Okänd analysprofil: {profile_name}]", []

    search_query = ANALYSIS_PROFILES[profile_name]["search_query"]
    hits = _collect_hits(search_query, top_k=top_k, doc_ids=doc_ids)

    context = _build_context_from_hits(hits, "Dokument")

    if doc_ids and len(doc_ids) > 1:
        prompt = _build_merged_analysis_prompt(profile_name, context)
    else:
        prompt = _build_analysis_prompt(profile_name, context)

    answer = call_llm(prompt)
    return answer, hits


# Svarar på en fri fråga baserat på relevanta dokumentutdrag.
def answer_query(
    query: str,
    top_k: int = TOP_K_DEFAULT,
    doc_id: Optional[str] = None,
    doc_ids: Optional[List[str]] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    hits = _collect_hits(query, top_k=top_k, doc_id=doc_id, doc_ids=doc_ids)

    if hits:
        context = "\n".join(
            [
                f"(Dokument {get_doc_name(hit['doc_id'])}, sida {hit['page_no']}, score {hit['score']:.3f}) "
                f"{_trim_snippet(hit['text'])}"
                for hit in hits
            ]
        )
    else:
        context = ""

    prompt = _build_question_prompt(query, context)
    answer = call_llm(prompt)

    return answer, hits


# Jämför två dokument utifrån vald analysprofil.
def compare_documents(
    profile_name: str,
    doc_a_id: str,
    doc_b_id: str,
    top_k: int = TOP_K_DEFAULT,
) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    if profile_name not in ANALYSIS_PROFILES:
        return f"[Okänd analysprofil: {profile_name}]", [], []

    search_query = ANALYSIS_PROFILES[profile_name]["search_query"]
    compare_top_k = max(top_k, 8)

    hits_a = search_embeddings(search_query, top_k=compare_top_k, doc_id=doc_a_id)
    hits_b = search_embeddings(search_query, top_k=compare_top_k, doc_id=doc_b_id)

    context_a = _build_context_from_hits(hits_a, "Dokument A")
    context_b = _build_context_from_hits(hits_b, "Dokument B")

    prompt = _build_compare_prompt(profile_name, context_a, context_b)
    answer = call_llm(prompt)

    return answer, hits_a, hits_b


# Jämför flera dokument utifrån vald analysprofil.
def compare_multiple_documents(
    profile_name: str,
    doc_ids: List[str],
    top_k: int = TOP_K_DEFAULT,
) -> Tuple[str, Dict[str, List[Dict[str, Any]]]]:
    if profile_name not in ANALYSIS_PROFILES:
        return f"[Okänd analysprofil: {profile_name}]", {}

    valid_doc_ids = [doc_id for doc_id in doc_ids if doc_id]
    if len(valid_doc_ids) < 2:
        return "Minst två dokument krävs för jämförelse.", {}

    search_query = ANALYSIS_PROFILES[profile_name]["search_query"]
    compare_top_k = max(top_k, 8)

    hits_map: Dict[str, List[Dict[str, Any]]] = {}
    contexts: List[Tuple[str, str]] = []

    for index, doc_id in enumerate(valid_doc_ids, start=1):
        hits = search_embeddings(search_query, top_k=compare_top_k, doc_id=doc_id)
        hits_map[doc_id] = hits
        context = _build_context_from_hits(hits, f"Dokument {index}")
        contexts.append((get_doc_name(doc_id), context))

    prompt = _build_multi_compare_prompt(profile_name, contexts)
    answer = call_llm(prompt)

    return answer, hits_map