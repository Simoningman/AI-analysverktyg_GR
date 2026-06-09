import json
import os
import re
import uuid
from datetime import datetime
from typing import Optional

import streamlit as st

# 🔒 Stäng av TensorFlow-stöd i Transformers
os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"

import rag
from utils import (
    basic_text_stats,
    create_pdf_bytes,
    delete_document,
    get_db,
    ingest_file,
    init_db,
    pdf_page_png_highlight,
)

# -------------------------------------------------
# Grundinställningar
# -------------------------------------------------
st.set_page_config(page_title="AI-Analysverktyg – GR", layout="wide")
init_db()


# -------------------------------------------------
# DB för sparade analyser
# -------------------------------------------------
# Skapar tabell för sparade analyser om den inte redan finns.
def init_saved_analyses_table() -> None:
    conn = get_db()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS saved_analyses (
            analysis_id TEXT PRIMARY KEY,
            analysis_type TEXT NOT NULL,
            profile TEXT,
            question TEXT,
            doc_ids_json TEXT NOT NULL,
            doc_names_json TEXT NOT NULL,
            answer TEXT NOT NULL,
            hits_json TEXT,
            top_k INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.commit()
    conn.close()


init_saved_analyses_table()


# -------------------------------------------------
# Hjälpfunktioner
# -------------------------------------------------
# Kortar långa filnamn så de visas snyggt i gränssnittet.
def _short_name(name: str, max_len: int = 60) -> str:
    name = name or ""
    return name if len(name) <= max_len else name[: max_len - 1] + "…"


# Skapar ett säkert filnamn för PDF-export utan specialtecken.
def _safe_filename(text: str, max_len: int = 140) -> str:
    safe = (text or "").strip().lower()
    safe = re.sub(r"\s+", "_", safe)
    safe = re.sub(r"[^a-z0-9_\-\.]", "", safe)
    safe = safe[:max_len] or "rapport"
    return safe if safe.endswith(".pdf") else f"{safe}.pdf"


# Hämtar första tillgängliga statistikvärde från möjliga nyckelnamn.
def _stats_value(stats_dict: dict, *keys, default=0):
    for key in keys:
        if key in stats_dict:
            return stats_dict[key]
    return default


# Hämtar dokumentnamn från databasen.
def _doc_name(doc_id: str) -> str:
    conn = get_db()
    row = conn.execute(
        "SELECT original_name FROM documents WHERE doc_id=?",
        (doc_id,),
    ).fetchone()
    conn.close()
    return row[0] if row else doc_id


# Hämtar flera dokumentnamn.
def _doc_names(doc_ids: list[str]) -> list[str]:
    return [_doc_name(doc_id) for doc_id in doc_ids]


# Returnerar snygg etikett för analystyp.
def _analysis_type_label(analysis_type: str) -> str:
    mapping = {
        "document": "🧠 Dokumentanalys",
        "question": "❓ Fråga till dokumenten",
        "merged": "📚 Samlad analys",
        "compare": "🔀 Dokumentjämförelse",
    }
    return mapping.get(analysis_type, analysis_type)


# Hämtar metadata och textinnehåll för ett dokument.
def _load_document_data(doc_id: str) -> Optional[dict]:
    conn = get_db()

    doc_info = conn.execute(
        """
        SELECT
            original_name,
            pages,
            file_type,
            file_size,
            text_length,
            category,
            tags_json,
            ingested_at
        FROM documents
        WHERE doc_id=?
        """,
        (doc_id,),
    ).fetchone()

    rows = conn.execute(
        "SELECT page_no, text FROM pages WHERE doc_id=? ORDER BY page_no",
        (doc_id,),
    ).fetchall()

    conn.close()

    if not doc_info:
        return None

    (
        name,
        pages,
        file_type,
        file_size,
        text_length,
        category,
        tags_json,
        ingested_at,
    ) = doc_info

    full_text = "\n".join([text for _, text in rows if text])

    try:
        tags = json.loads(tags_json or "[]")
    except Exception:
        tags = []

    return {
        "doc_id": doc_id,
        "name": name,
        "pages": pages,
        "file_type": file_type,
        "file_size": file_size,
        "text_length": text_length,
        "category": category,
        "tags": tags,
        "ingested_at": ingested_at,
        "rows": rows,
        "full_text": full_text,
    }


# Bygger sökväg till sparad råfil på disk.
def _raw_file_path(doc_id: str, name: str) -> str:
    return f"data/raw/{doc_id}_{name}"


# Visar grundläggande textstatistik för dokumentinnehåll.
def render_stats(stats: dict, full_text: str, pages: int | None = None) -> None:
    chars = _stats_value(
        stats,
        "Tecken (inkl. mellanslag)",
        "tecken_med_mellanslag",
        "tecken",
    )
    words = _stats_value(stats, "Ord", "ord")
    lines = (
        sum(1 for line in full_text.splitlines() if line.strip())
        if isinstance(full_text, str)
        else 0
    )

    st.markdown("**Grundstatistik**")

    if pages is not None:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Tecken", f"{chars:,}".replace(",", " "))
        col2.metric("Ord", f"{words:,}".replace(",", " "))
        col3.metric("Rader", f"{lines:,}".replace(",", " "))
        col4.metric("Sidor", f"{pages}")
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric("Tecken", f"{chars:,}".replace(",", " "))
        col2.metric("Ord", f"{words:,}".replace(",", " "))
        col3.metric("Rader", f"{lines:,}".replace(",", " "))


# Hanterar uppladdning och bearbetning av filer till databas och embeddings.
def _handle_file_uploads(files) -> None:
    if not files:
        return

    for uploaded_file in files:
        with st.spinner(f"Bearbetar {uploaded_file.name} och skapar embeddings..."):
            try:
                doc_id = ingest_file(uploaded_file)
                rag.process_document(doc_id)
                st.success(
                    f"✅ {uploaded_file.name} sparad i databasen och embeddings skapade"
                )
            except Exception as exc:
                st.error(f"Fel vid inläsning eller embedding av {uploaded_file.name}: {exc}")


# Sparar vald PDF-sida till session state för förhandsvisning.
def _set_pdf_preview(
    doc_id: str,
    name: str,
    page_no: int,
    query: str = "",
    scale: float = 2.0,
) -> None:
    pdf_path = _raw_file_path(doc_id, name)

    try:
        with open(pdf_path, "rb") as file:
            raw = file.read()

        st.session_state.selected_doc = doc_id
        st.session_state.view_pdf = {
            "name": name,
            "page": int(page_no),
            "query": query,
            "scale": scale,
            "raw": raw,
        }
    except FileNotFoundError:
        st.error("Kunde inte hitta PDF-filen på disken.")


# Nollställer analysrelaterad session state.
def _clear_analysis_state() -> None:
    st.session_state.analysis_answer = None
    st.session_state.analysis_hits = None
    st.session_state.analysis_profile = None
    st.session_state.multi_analysis = {}
    st.session_state.multi_profile = None
    st.session_state.single_analysis_result = None
    st.session_state.single_analysis_profile = None
    st.session_state.merged_analysis_result = None
    st.session_state.merged_analysis_profile = None
    st.session_state.compare_result = None
    st.session_state.question_result = None
    st.session_state.question_text = ""
    st.session_state.open_saved_analysis = None


# Kör jämförelse för 2 eller flera dokument.
def _run_compare(profile: str, compare_doc_ids: list[str], top_k: int) -> dict:
    try:
        if len(compare_doc_ids) < 2:
            return {
                "profile": profile,
                "doc_ids": compare_doc_ids,
                "text": "Välj minst två dokument för att kunna jämföra.",
                "hits": {},
            }

        if len(compare_doc_ids) == 2:
            doc_a, doc_b = compare_doc_ids
            text, hits_a, hits_b = rag.compare_documents(
                profile,
                doc_a,
                doc_b,
                top_k=top_k,
            )
            return {
                "profile": profile,
                "doc_ids": compare_doc_ids,
                "text": text,
                "hits": {
                    doc_a: hits_a,
                    doc_b: hits_b,
                },
            }

        compare_many = getattr(rag, "compare_multiple_documents", None)
        if compare_many is None:
            return {
                "profile": profile,
                "doc_ids": compare_doc_ids,
                "text": (
                    "Flerdokumentsjämförelse är ännu inte implementerad i rag.py.\n\n"
                    "Lägg till funktionen `compare_multiple_documents(profile, doc_ids, top_k=...)` "
                    "för att kunna jämföra 3 eller fler dokument samtidigt."
                ),
                "hits": {},
            }

        text, hits_map = compare_many(
            profile,
            compare_doc_ids,
            top_k=top_k,
        )
        return {
            "profile": profile,
            "doc_ids": compare_doc_ids,
            "text": text,
            "hits": hits_map or {},
        }

    except Exception as exc:
        return {
            "profile": profile,
            "doc_ids": compare_doc_ids,
            "text": f"Fel vid jämförelse: {exc}",
            "hits": {},
        }


# Visar markerade dokument i samma kortlayout i analysvyerna.
def _render_selected_docs_cards(doc_ids: list[str], intro_text: str) -> None:
    st.markdown(
        f"<p class='analysis-intro'>{intro_text}</p>",
        unsafe_allow_html=True,
    )

    st.markdown(
        f"<div class='compare-muted'>Följande <b>{len(doc_ids)}</b> dokument ingår:</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div class='compare-grid'>", unsafe_allow_html=True)

    for doc_id in doc_ids:
        st.markdown(
            f"""
            <div class='compare-card'>
                <span class='compare-icon'>📄</span>
                <span>{_doc_name(doc_id)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)


# -------------------------------------------------
# Sparade analyser
# -------------------------------------------------
# Sparar analysresultat permanent i databasen.
def save_analysis_result(
    analysis_type: str,
    doc_ids: list[str],
    answer: str,
    hits,
    top_k: int,
    profile: Optional[str] = None,
    question: Optional[str] = None,
) -> str:
    analysis_id = str(uuid.uuid4())
    doc_names = _doc_names(doc_ids)

    conn = get_db()
    conn.execute(
        """
        INSERT INTO saved_analyses (
            analysis_id,
            analysis_type,
            profile,
            question,
            doc_ids_json,
            doc_names_json,
            answer,
            hits_json,
            top_k
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            analysis_id,
            analysis_type,
            profile,
            question,
            json.dumps(doc_ids, ensure_ascii=False),
            json.dumps(doc_names, ensure_ascii=False),
            answer,
            json.dumps(hits or {}, ensure_ascii=False),
            top_k,
        ),
    )
    conn.commit()
    conn.close()
    return analysis_id


# Hämtar alla sparade analyser, nyaste först.
def get_saved_analyses() -> list[dict]:
    conn = get_db()
    rows = conn.execute(
        """
        SELECT
            analysis_id,
            analysis_type,
            profile,
            question,
            doc_ids_json,
            doc_names_json,
            answer,
            hits_json,
            top_k,
            created_at
        FROM saved_analyses
        ORDER BY datetime(created_at) DESC, rowid DESC
        """
    ).fetchall()
    conn.close()

    results = []
    for row in rows:
        (
            analysis_id,
            analysis_type,
            profile,
            question,
            doc_ids_json,
            doc_names_json,
            answer,
            hits_json,
            top_k,
            created_at,
        ) = row

        try:
            doc_ids = json.loads(doc_ids_json or "[]")
        except Exception:
            doc_ids = []

        try:
            doc_names = json.loads(doc_names_json or "[]")
        except Exception:
            doc_names = []

        try:
            hits = json.loads(hits_json or "[]")
        except Exception:
            hits = []

        results.append(
            {
                "analysis_id": analysis_id,
                "analysis_type": analysis_type,
                "profile": profile,
                "question": question,
                "doc_ids": doc_ids,
                "doc_names": doc_names,
                "answer": answer,
                "hits": hits,
                "top_k": top_k,
                "created_at": created_at,
            }
        )

    return results


# Tar bort en sparad analys.
def delete_saved_analysis(analysis_id: str) -> None:
    conn = get_db()
    conn.execute("DELETE FROM saved_analyses WHERE analysis_id=?", (analysis_id,))
    conn.commit()
    conn.close()


# -------------------------------------------------
# Session state
# -------------------------------------------------
DEFAULT_SESSION_STATE = {
    "selected_doc": None,
    "selected_docs": [],
    "view_pdf": None,
    "analysis_answer": None,
    "analysis_hits": None,
    "analysis_profile": None,
    "multi_analysis": {},
    "multi_profile": None,
    "single_analysis_result": None,
    "single_analysis_profile": None,
    "merged_analysis_result": None,
    "merged_analysis_profile": None,
    "compare_result": None,
    "question_result": None,
    "question_text": "",
    "open_saved_analysis": None,
}

for key, value in DEFAULT_SESSION_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# -------------------------------------------------
# Sidebar
# -------------------------------------------------
st.sidebar.markdown(
    "<h2 style='margin-bottom:0.3rem;'>📚 AI-Analysverktyg</h2>"
    "<p style='font-size:0.8rem;color:#6B7280;margin-top:0;'>GöteborgsRegionen</p>",
    unsafe_allow_html=True,
)

st.markdown(
    """
    <style>
    section[data-testid="stSidebar"] {
        min-width: 320px !important;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        display: block;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] label p {
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        margin-bottom: 0;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] {
        max-height: 320px;
        overflow-y: auto;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

conn = get_db()
docs = conn.execute(
    """
    SELECT
        doc_id,
        original_name,
        pages,
        file_type,
        category
    FROM documents
    ORDER BY original_name ASC
    """
).fetchall()
conn.close()

with st.sidebar.expander("📂 Dokument", expanded=True):
    if not docs:
        st.caption("Inga dokument uppladdade ännu.")
        st.session_state.selected_docs = []
        st.session_state.selected_doc = None
    else:
        options = []
        labels = {}

        for doc_id, original_name, pages, file_type, category in docs:
            type_label = (file_type or "okänd").upper()
            category_label = category or "Ingen kategori"
            label = (
                f"{_short_name(original_name, 28)} "
                f"· {type_label} "
                f"· {pages or '—'} sidor "
                f"· {category_label}"
            )
            options.append(doc_id)
            labels[doc_id] = label

        st.markdown("**Markera dokument som ska ingå i analys:**")

        selected_docs_new = []
        for doc_id in options:
            checked = st.checkbox(
                labels.get(doc_id, str(doc_id)),
                value=doc_id in st.session_state.selected_docs,
                key=f"multi_doc_{doc_id}",
            )
            if checked:
                selected_docs_new.append(doc_id)

        st.session_state.selected_docs = selected_docs_new

        if st.session_state.selected_doc not in selected_docs_new:
            st.session_state.selected_doc = (
                selected_docs_new[0] if selected_docs_new else None
            )

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigering",
    [
        "⚙️ Dokumenthantering",
        "🔍 Textsök",
        "🧠 Analyser",
        "🗂️ Sparade analyser",
    ],
)

if "prev_page" not in st.session_state:
    st.session_state.prev_page = page

if page != st.session_state.prev_page:
    st.session_state.view_pdf = None
    st.session_state.prev_page = page


# -------------------------------------------------
# Huvudrubrik
# -------------------------------------------------
st.markdown(
    "<h1 style='margin-bottom:0.2rem;'>AI-analysverktyg – GöteborgsRegionen</h1>",
    unsafe_allow_html=True,
)
st.caption("Ladda upp dokument, sök i dem och gör analyser.")


# -------------------------------------------------
# Sida 1 – Dokumenthantering
# -------------------------------------------------
# Visar uppladdning, dokumentdetaljer och dokumentförhandsvisning.
def page_upload_and_docs() -> None:
    st.markdown("## 📤 Ladda upp nya dokument")

    st.markdown(
        """
        <style>
        div[data-testid="stFileUploader"] section div:nth-child(2) {
            display: none !important;
        }

        div[data-testid="stFileUploader"] section div:nth-child(1) {
            font-size: 0 !important;
        }

        div[data-testid="stFileUploader"] section div:nth-child(1)::after {
            content: "Dra och släpp filer här";
            font-size: 14px;
            color: #4a4a4a;
        }

        div[data-testid="stFileUploader"] section button {
            font-size: 0 !important;
        }

        div[data-testid="stFileUploader"] section button::after {
            content: "Välj filer";
            font-size: 14px;
            font-weight: 500;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        "📥 **Dra och släpp filer här eller klicka på knappen för att välja filer**"
    )
    st.caption("Max 200MB per fil · PDF, DOCX, PPTX, XLSX, XLS, CSV, TXT, MD, HTML")

    files = st.file_uploader(
        " ",
        type=["pdf", "docx", "pptx", "xlsx", "xls", "csv", "txt", "md", "html"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    _handle_file_uploads(files)

    st.markdown("---")

    if not st.session_state.selected_doc:
        st.markdown("## 📄 Detaljer för valt dokument")
        st.info("Välj ett dokument i sidomenyn till vänster.")
        return

    doc_id = st.session_state.selected_doc
    document = _load_document_data(doc_id)

    if not document:
        st.markdown("## 📄 Detaljer för valt dokument")
        st.warning("Kunde inte hitta dokumentet i databasen.")
        return

    name = document["name"]
    pages = document["pages"]
    full_text = document["full_text"]
    file_type = (document.get("file_type") or "okänd").upper()
    file_size = document.get("file_size") or 0
    text_length = document.get("text_length") or 0
    category = document.get("category") or "Ingen kategori"
    ingested_at = document.get("ingested_at") or "-"
    tags = document.get("tags") or []

    col_title, col_delete = st.columns([7, 1])

    with col_title:
        st.markdown("## 📄 Detaljer för valt dokument")
        st.caption(name)

    with col_delete:
        if st.button("🗑️ Ta bort", key="delete_doc", type="secondary"):
            delete_document(doc_id)
            st.success(
                f"Dokumentet '{name}' och alla tillhörande embeddings har tagits bort."
            )

            st.session_state.selected_doc = None
            st.session_state.view_pdf = None
            _clear_analysis_state()

            if doc_id in st.session_state.selected_docs:
                st.session_state.selected_docs = [
                    d for d in st.session_state.selected_docs if d != doc_id
                ]

            st.rerun()

    meta_col1, meta_col2, meta_col3, meta_col4 = st.columns(4)
    meta_col1.metric("Filtyp", file_type)
    meta_col2.metric("Filstorlek", f"{file_size / 1024:.1f} KB")
    meta_col3.metric("Textlängd", f"{text_length:,}".replace(",", " "))
    meta_col4.metric("Kategori", category)
    st.caption(f"Uppladdad: {ingested_at}")

    if tags:
        st.caption("Taggar: " + ", ".join(tags))

    selected_docs_for_analysis = st.session_state.get("selected_docs", [])

    if len(selected_docs_for_analysis) > 1:
        st.markdown("### 📚 Valda dokument")

        docs_data = []
        for selected_analysis_doc_id in selected_docs_for_analysis:
            doc_data = _load_document_data(selected_analysis_doc_id)
            if doc_data:
                docs_data.append(doc_data)

        if not docs_data:
            st.info("Kunde inte läsa in de valda dokumenten.")
            return

        tabs = st.tabs([doc["name"] for doc in docs_data])

        for tab, doc in zip(tabs, docs_data):
            with tab:
                doc_file_type = (doc.get("file_type") or "okänd").upper()
                doc_file_size = doc.get("file_size") or 0
                doc_text_length = doc.get("text_length") or 0
                doc_category = doc.get("category") or "Ingen kategori"
                doc_ingested_at = doc.get("ingested_at") or "-"
                doc_tags = doc.get("tags") or []

                meta_col1, meta_col2, meta_col3, meta_col4 = st.columns(4)
                meta_col1.metric("Filtyp", doc_file_type)
                meta_col2.metric("Filstorlek", f"{doc_file_size / 1024:.1f} KB")
                meta_col3.metric("Textlängd", f"{doc_text_length:,}".replace(",", " "))
                meta_col4.metric("Kategori", doc_category)
                st.caption(f"Uppladdad: {doc_ingested_at}")

                if doc_tags:
                    st.caption("Taggar: " + ", ".join(doc_tags))

                stats = basic_text_stats(doc["full_text"])
                render_stats(stats, doc["full_text"], doc["pages"])

                with st.expander("Visa hela texten", expanded=False):
                    st.text(doc["full_text"])

                if doc["name"].lower().endswith(".pdf"):
                    pdf_path = _raw_file_path(doc["doc_id"], doc["name"])

                    if os.path.exists(pdf_path):
                        max_page = doc["pages"] or 1

                        page_to_show = st.number_input(
                            "Välj sida att visa som bild",
                            min_value=1,
                            max_value=max_page,
                            value=1,
                            step=1,
                            key=f"preview_page_picker_{doc['doc_id']}",
                        )

                        if st.button(
                            "🖼️ Visa vald sida som bild",
                            key=f"show_pdf_{doc['doc_id']}",
                        ):
                            _set_pdf_preview(
                                doc["doc_id"],
                                doc["name"],
                                int(page_to_show),
                            )
                    else:
                        st.caption("Ingen rå-PDF hittades på disk.")
    else:
        stats = basic_text_stats(full_text)
        render_stats(stats, full_text, pages)

        with st.expander("Visa hela texten"):
            st.text(full_text)

        if name.lower().endswith(".pdf"):
            pdf_path = _raw_file_path(doc_id, name)

            if os.path.exists(pdf_path):
                max_page = pages or 1

                page_to_show = st.number_input(
                    "Välj sida att visa som bild",
                    min_value=1,
                    max_value=max_page,
                    value=1,
                    step=1,
                    key="preview_page_picker_single",
                )

                if st.button("🖼️ Visa vald sida som bild", key="show_pdf_single"):
                    _set_pdf_preview(doc_id, name, int(page_to_show))
            else:
                st.caption("Ingen rå-PDF hittades på disk.")


# -------------------------------------------------
# Sida 2 – Textsök
# -------------------------------------------------
# Söker direkt i lagrad dokumenttext och grupperar träffar per dokument.
def page_text_search() -> None:
    st.markdown("## 🔍 Sök i alla dokument")

    query = st.text_input("Sökord eller fras:", "")

    if not query:
        st.info("Skriv något att söka efter.")
        return

    conn = get_db()
    hits = conn.execute(
        """
        SELECT d.doc_id, d.original_name, p.page_no, p.text
        FROM pages p
        JOIN documents d ON d.doc_id = p.doc_id
        WHERE LOWER(p.text) LIKE ?
        ORDER BY d.original_name, p.page_no
        LIMIT 1000
        """,
        (f"%{query.lower()}%",),
    ).fetchall()
    conn.close()

    if not hits:
        st.warning("Inga träffar hittades.")
        return

    st.write(
        f"Totalt **{len(hits)}** träffar i **{len(set((h[0], h[1]) for h in hits))}** dokument."
    )

    from collections import defaultdict

    grouped = defaultdict(list)
    for doc_id, name, page_no, text in hits:
        grouped[(doc_id, name)].append((page_no, text))

    compact = st.checkbox("Kompakt läge", value=True)
    per_doc_limit = st.slider("Max träffar per fil", 3, 20, 5, 1)

    if compact:
        st.markdown(
            """
            <style>
              .markdown-text-container p { margin: 0.2rem 0 !important; line-height: 1.25; }
              mark { background: #FFF59D; }
            </style>
            """,
            unsafe_allow_html=True,
        )

    for (doc_id, name), items in grouped.items():
        st.markdown(f"### 📄 {name}  —  {len(items)} träffar")
        show_count = min(per_doc_limit, len(items))

        for idx, (page_no, text) in enumerate(items[:show_count]):
            snippet = (text or "").replace("\n", " ")
            max_len = 220 if compact else 360
            if len(snippet) > max_len:
                snippet = snippet[:max_len] + "…"

            pattern = re.compile(re.escape(query), re.IGNORECASE)
            highlighted_snippet = pattern.sub(
                lambda match: f"<mark>{match.group(0)}</mark>",
                snippet,
            )

            col_left, col_right = st.columns([8, 2])

            with col_left:
                st.markdown(
                    f"**Sida {page_no}** — …{highlighted_snippet}…",
                    unsafe_allow_html=True,
                )

            with col_right:
                if name.lower().endswith(".pdf"):
                    if st.button(
                        f"🖼️ Visa sida {page_no}",
                        key=f"show_{doc_id}_{page_no}_{idx}",
                    ):
                        _set_pdf_preview(
                            doc_id,
                            name,
                            int(page_no),
                            query=query,
                            scale=3.0,
                        )

        if len(items) > show_count:
            st.caption(
                f"…{len(items) - show_count} fler träffar – öka 'Max träffar per fil' ovan."
            )


# -------------------------------------------------
# Sida 3 – Analyser
# -------------------------------------------------
# Visar analysprofiler för dokumentanalys, helhetsanalys,
# dokumentjämförelse och fråga till dokumenten.
def page_analysis() -> None:
    st.markdown(
        """
        <style>
        .analysis-hero {
            padding: 1rem 1.2rem;
            border: 1px solid #E5E7EB;
            border-radius: 16px;
            background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%);
            margin-bottom: 1rem;
        }

        .analysis-hero-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #1F2937;
            margin-bottom: 0.25rem;
        }

        .analysis-hero-text {
            color: #6B7280;
            font-size: 0.95rem;
        }

        .analysis-intro {
            color: #6B7280;
            margin-bottom: 0.6rem;
        }

        div.stButton > button {
            width: 100%;
            min-height: 56px;
            border-radius: 14px;
            border: 1px solid #D6DCE5;
            background: #FFFFFF;
            color: #1F2937;
            font-weight: 600;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
            transition: all 0.18s ease;
        }

        div.stButton > button:hover {
            border-color: #A9B8CC;
            background: #F8FAFC;
            color: #111827;
        }

        div.stButton > button:focus {
            outline: none;
            box-shadow: 0 0 0 0.2rem rgba(59, 130, 246, 0.15);
        }

        .block-container {
            padding-top: 2rem;
        }

        .compare-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
            gap: 10px;
            margin-bottom: 1rem;
        }

        .compare-card {
            border: 1px solid #E5E7EB;
            border-radius: 14px;
            background: #FFFFFF;
            padding: 0.7rem 0.9rem;
            font-size: 0.95rem;
            color: #1F2937;
            display: flex;
            align-items: center;
            gap: 8px;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
            transition: all 0.15s ease;
        }

        .compare-card:hover {
            border-color: #A9B8CC;
            background: #F8FAFC;
        }

        .compare-icon {
            font-size: 1rem;
        }

        .compare-muted {
            color: #6B7280;
            font-size: 0.92rem;
            margin-bottom: 0.6rem;
        }

        .saved-card {
            border: 1px solid #E5E7EB;
            border-radius: 16px;
            background: #FFFFFF;
            padding: 1rem 1rem 0.9rem 1rem;
            margin-bottom: 1rem;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
        }

        .saved-type {
            font-size: 1rem;
            font-weight: 700;
            color: #1F2937;
            margin-bottom: 0.3rem;
        }

        .saved-meta {
            color: #6B7280;
            font-size: 0.92rem;
            margin-bottom: 0.25rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("## 🧠 Analyser")

    st.markdown(
        """
        <div class="analysis-hero">
            <div class="analysis-hero-title">Välj analysläge</div>
            <div class="analysis-hero-text">
                Dokumentanalys, Helhetsanalys, Dokumentjämförelse och Fråga AI visas i separata vyer för att göra resultatet tydligare.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected_docs = st.session_state.get("selected_docs", []) or []
    selected_doc = st.session_state.get("selected_doc")
    doc_ids = selected_docs if selected_docs else ([selected_doc] if selected_doc else [])

    if not doc_ids:
        st.info("Välj minst ett dokument i sidomenyn först.")
        return

    profiles = list(getattr(rag, "ANALYSIS_PROFILES", {}).keys())
    if not profiles:
        st.error("Hittade inga analysprofiler i rag.py (ANALYSIS_PROFILES).")
        return

    top_k = st.slider("Hur många relevanta utdrag ska användas?", 4, 16, 8, 1)

    tab_analysis, tab_merged, tab_compare, tab_question = st.tabs(
        ["🧠 Dokumentanalys", "📚 Helhetsanalys", "🔀 Dokumentjämförelse", "❓ Fråga AI"]
    )

    # -------------------------------------------------
    # TAB 1 – DOKUMENTANALYS
    # -------------------------------------------------
    with tab_analysis:
        _render_selected_docs_cards(
            doc_ids,
            "Analysera markerade dokument var för sig. Du får en separat rapport per dokument.",
        )

        default_profile = st.session_state.get("single_analysis_profile") or profiles[0]
        single_profile = st.selectbox(
            "Profil för dokumentanalys",
            options=profiles,
            index=profiles.index(default_profile) if default_profile in profiles else 0,
            key="single_profile_select",
        )

        col1, col2 = st.columns([2, 2])

        with col1:
            if st.button(
                "🧠 Kör dokumentanalys",
                type="secondary",
                key="run_single_analysis",
            ):
                results_for_profile = {}

                progress = st.progress(0)
                status = st.empty()

                for index, doc_id in enumerate(doc_ids, start=1):
                    status.write(
                        f"Analyserar: **{_doc_name(doc_id)}** ({index}/{len(doc_ids)})"
                    )

                    try:
                        answer, hits = rag.analyze_document(
                            single_profile,
                            [doc_id],
                            top_k=top_k,
                        )
                    except Exception as exc:
                        answer, hits = f"Fel vid analys: {exc}", []

                    results_for_profile[doc_id] = {
                        "answer": answer,
                        "hits": hits,
                    }
                    progress.progress(int(index / len(doc_ids) * 100))

                    save_analysis_result(
                        analysis_type="document",
                        profile=single_profile,
                        question=None,
                        doc_ids=[doc_id],
                        answer=answer,
                        hits=hits,
                        top_k=top_k,
                    )

                status.empty()
                progress.empty()

                st.session_state.multi_analysis[single_profile] = results_for_profile
                st.session_state.multi_profile = single_profile
                st.session_state.single_analysis_profile = single_profile
                st.session_state.single_analysis_result = {
                    "profile": single_profile,
                    "doc_ids": doc_ids,
                }

        with col2:
            if st.button(
                "🧹 Rensa dokumentanalys",
                type="secondary",
                key="clear_single_analysis",
            ):
                st.session_state.single_analysis_result = None
                st.session_state.single_analysis_profile = None
                st.session_state.multi_profile = None

        single_result = st.session_state.get("single_analysis_result")
        active_profile = st.session_state.get("multi_profile")

        if single_result and active_profile and active_profile in st.session_state.multi_analysis:
            st.markdown("---")
            st.subheader("📄 Resultat per dokument")
            st.caption(f"Profil: {active_profile}")

            results = st.session_state.multi_analysis[active_profile]
            result_doc_ids = [doc_id for doc_id in doc_ids if doc_id in results]

            if not result_doc_ids:
                st.info("Det finns inga resultat att visa för vald analys ännu.")
            else:
                tab_labels = [_doc_name(doc_id) for doc_id in result_doc_ids]
                result_tabs = st.tabs(tab_labels)

                for tab, doc_id in zip(result_tabs, result_doc_ids):
                    data = results.get(doc_id, {"answer": "", "hits": []})
                    answer = data.get("answer", "")
                    hits = data.get("hits", [])

                    with tab:
                        st.caption(f"Analys av dokument: {_doc_name(doc_id)}")
                        st.markdown(answer)

                        pdf_data = create_pdf_bytes(
                            f"Analysrapport – {active_profile}",
                            answer,
                        )
                        filename = _safe_filename(
                            f"analys_{active_profile}_{datetime.now().strftime('%Y%m%d_%H%M')}"
                        )

                        st.download_button(
                            label="💾 Spara analys som PDF",
                            data=pdf_data,
                            file_name=filename,
                            mime="application/pdf",
                            key=f"dl_analysis_{active_profile}_{doc_id}",
                        )

                        if hits:
                            with st.expander("📄 Visa relevanta utdrag (källor)", expanded=False):
                                for hit_index, hit in enumerate(hits):
                                    text = (hit.get("text") or "").replace("\n", " ")
                                    snippet = text[:350] + ("…" if len(text) > 350 else "")

                                    hit_doc_id = hit["doc_id"]
                                    page_no = int(hit["page_no"])
                                    name = _doc_name(hit_doc_id)

                                    col_left, col_right = st.columns([8, 2])

                                    with col_left:
                                        st.markdown(f"**📄 {name} – sida {page_no}**  \n{snippet}")

                                    with col_right:
                                        if name.lower().endswith(".pdf"):
                                            if st.button(
                                                f"🖼️ Visa sida {page_no}",
                                                key=f"multi_show_{active_profile}_{doc_id}_{hit_doc_id}_{page_no}_{hit_index}",
                                            ):
                                                _set_pdf_preview(
                                                    hit_doc_id,
                                                    name,
                                                    page_no,
                                                    scale=3.0,
                                                )
                        else:
                            st.info("Inga relevanta utdrag hittades.")
        else:
            st.info("Välj profil och kör dokumentanalys för att visa resultat.")

    # -------------------------------------------------
    # TAB 2 – HELHETSANALYS
    # -------------------------------------------------
    with tab_merged:
        _render_selected_docs_cards(
            doc_ids,
            "Analysera flera markerade dokument som ett gemensamt underlag i en och samma rapport.",
        )

        default_profile = st.session_state.get("merged_analysis_profile") or profiles[0]
        merged_profile = st.selectbox(
            "Profil för helhetsanalys",
            options=profiles,
            index=profiles.index(default_profile) if default_profile in profiles else 0,
            key="merged_profile_select",
        )

        col1, col2 = st.columns([2, 2])

        with col1:
            if st.button(
                "📚 Skapa helhetsanalys",
                type="secondary",
                key="run_merged_analysis",
            ):
                with st.spinner("Skapar helhetsanalys..."):
                    try:
                        answer, hits = rag.analyze_document(
                            merged_profile,
                            doc_ids=doc_ids,
                            top_k=top_k,
                        )

                        st.session_state.merged_analysis_result = {
                            "profile": merged_profile,
                            "doc_ids": doc_ids,
                            "answer": answer,
                            "hits": hits,
                        }
                        st.session_state.merged_analysis_profile = merged_profile

                        save_analysis_result(
                            analysis_type="merged",
                            profile=merged_profile,
                            question=None,
                            doc_ids=doc_ids,
                            answer=answer,
                            hits=hits,
                            top_k=top_k,
                        )

                    except Exception as exc:
                        st.session_state.merged_analysis_result = {
                            "profile": merged_profile,
                            "doc_ids": doc_ids,
                            "answer": f"Fel vid helhetsanalys: {exc}",
                            "hits": [],
                        }
                        st.session_state.merged_analysis_profile = merged_profile

        with col2:
            if st.button(
                "🧹 Rensa helhetsanalys",
                type="secondary",
                key="clear_merged_analysis",
            ):
                st.session_state.merged_analysis_result = None
                st.session_state.merged_analysis_profile = None

        merged_result = st.session_state.get("merged_analysis_result")
        if merged_result:
            st.markdown("---")
            st.subheader("📚 Helhetsanalys")

            merged_names = ", ".join(
                [_doc_name(doc_id) for doc_id in merged_result.get("doc_ids", [])]
            )
            st.caption(
                f"Profil: {merged_result['profile']} • Dokument: {merged_names}"
            )

            st.markdown(merged_result["answer"])

            pdf_data = create_pdf_bytes(
                f"Helhetsanalys – {merged_result['profile']}",
                merged_result["answer"],
            )
            filename = _safe_filename(
                f"helhetsanalys_{merged_result['profile']}_{datetime.now().strftime('%Y%m%d_%H%M')}"
            )

            merged_ids_for_key = "_".join(merged_result.get("doc_ids", []))

            st.download_button(
                label="💾 Spara helhetsanalys som PDF",
                data=pdf_data,
                file_name=filename,
                mime="application/pdf",
                key=f"dl_merged_{merged_result['profile']}_{merged_ids_for_key}",
            )

            hits = merged_result.get("hits", [])
            if hits:
                with st.expander("📄 Visa relevanta utdrag (källor)", expanded=False):
                    for hit_index, hit in enumerate(hits):
                        text = (hit.get("text") or "").replace("\n", " ")
                        snippet = text[:350] + ("…" if len(text) > 350 else "")

                        hit_doc_id = hit["doc_id"]
                        page_no = int(hit["page_no"])
                        name = _doc_name(hit_doc_id)

                        col_left, col_right = st.columns([8, 2])

                        with col_left:
                            st.markdown(f"**📄 {name} – sida {page_no}**  \n{snippet}")

                        with col_right:
                            if name.lower().endswith(".pdf"):
                                if st.button(
                                    f"🖼️ Visa sida {page_no}",
                                    key=f"merged_show_{hit_doc_id}_{page_no}_{hit_index}",
                                ):
                                    _set_pdf_preview(hit_doc_id, name, page_no, scale=3.0)
            else:
                st.info("Inga relevanta utdrag hittades.")
        else:
            st.info("Välj profil och skapa helhetsanalys för att visa resultat.")

    # -------------------------------------------------
    # TAB 3 – JÄMFÖRELSE
    # -------------------------------------------------
    with tab_compare:
        compare_doc_ids = doc_ids

        if len(compare_doc_ids) < 2:
            st.warning("Markera minst två dokument i sidomenyn för att kunna jämföra.")
        else:
            _render_selected_docs_cards(
                compare_doc_ids,
                "Jämför två eller flera dokument som redan är markerade i sidomenyn.",
            )

            default_profile = st.session_state.get("multi_profile") or profiles[0]
            compare_profile = st.selectbox(
                "Profil att jämföra utifrån",
                options=profiles,
                index=profiles.index(default_profile) if default_profile in profiles else 0,
                key="compare_profile",
            )

            col1, col2 = st.columns([2, 2])

            with col1:
                if st.button(
                    "🔀 Skapa jämförelserapport",
                    type="secondary",
                    key="compare_run",
                ):
                    with st.spinner("Skapar jämförelse..."):
                        st.session_state.compare_result = _run_compare(
                            compare_profile,
                            compare_doc_ids,
                            top_k,
                        )

                        compare_result = st.session_state.compare_result
                        if compare_result:
                            save_analysis_result(
                                analysis_type="compare",
                                profile=compare_profile,
                                question=None,
                                doc_ids=compare_doc_ids,
                                answer=compare_result.get("text", ""),
                                hits=compare_result.get("hits", {}),
                                top_k=top_k,
                            )

            with col2:
                if st.button(
                    "🧹 Rensa jämförelse",
                    type="secondary",
                    key="compare_clear",
                ):
                    st.session_state.compare_result = None

            compare_result = st.session_state.get("compare_result")
            if compare_result:
                st.markdown("---")
                st.subheader("🔀 Jämförelserapport")

                compared_names = ", ".join(
                    [_doc_name(doc_id) for doc_id in compare_result.get("doc_ids", [])]
                )
                st.caption(
                    f"Profil: {compare_result['profile']} • Dokument: {compared_names}"
                )

                st.markdown(compare_result["text"])

                pdf_data = create_pdf_bytes("Jämförelserapport", compare_result["text"])
                filename = _safe_filename(
                    f"jamforelse_{compare_result['profile']}_{datetime.now().strftime('%Y%m%d_%H%M')}"
                )

                compare_ids_for_key = "_".join(compare_result.get("doc_ids", []))

                st.download_button(
                    label="💾 Spara jämförelse som PDF",
                    data=pdf_data,
                    file_name=filename,
                    mime="application/pdf",
                    key=f"dl_compare_{compare_result['profile']}_{compare_ids_for_key}",
                )

                hits_map = compare_result.get("hits", {})
                with st.expander("📄 Visa relevanta utdrag (källor)", expanded=False):
                    for doc_id in compare_result.get("doc_ids", []):
                        st.markdown(f"### {_doc_name(doc_id)}")

                        doc_hits = hits_map.get(doc_id, [])
                        if not doc_hits:
                            st.caption("Inga utdrag för detta dokument.")
                            continue

                        for hit_index, hit in enumerate(doc_hits):
                            text = (hit.get("text") or "").replace("\n", " ")
                            snippet = text[:350] + ("…" if len(text) > 350 else "")
                            page_no = int(hit["page_no"])

                            col_left, col_right = st.columns([8, 2])

                            with col_left:
                                st.markdown(f"**Sida {page_no}**  \n{snippet}")

                            with col_right:
                                name = _doc_name(doc_id)
                                if name.lower().endswith(".pdf"):
                                    if st.button(
                                        f"🖼️ Visa sida {page_no}",
                                        key=f"compare_show_{doc_id}_{page_no}_{hit_index}",
                                    ):
                                        _set_pdf_preview(doc_id, name, page_no, scale=3.0)
            else:
                st.info("Välj profil och skapa jämförelserapport för att visa resultat.")

    # -------------------------------------------------
    # TAB 4 – FRÅGA TILL DOKUMENTEN
    # -------------------------------------------------
    with tab_question:
        _render_selected_docs_cards(
            doc_ids,
            "Ställ en egen fråga till de markerade dokumenten och få svar baserat på relevanta utdrag.",
        )

        question_value = st.text_area(
            "Skriv din fråga",
            value=st.session_state.get("question_text", ""),
            placeholder="Exempel: Vad skiljer dokumenten åt? Vad är likheterna? Vad sägs om ekonomi och största risker?",
            height=120,
            key="question_input",
        )

        col1, col2 = st.columns([2, 2])

        with col1:
            if st.button(
                "❓ Ställ fråga",
                type="secondary",
                key="run_question",
            ):
                st.session_state.question_text = question_value

                if not question_value.strip():
                    st.session_state.question_result = {
                        "question": "",
                        "answer": "Skriv en fråga först.",
                        "hits": [],
                        "doc_ids": doc_ids,
                    }
                else:
                    with st.spinner("Söker i dokumenten och formulerar svar..."):
                        try:
                            answer, hits = rag.answer_query(
                                question_value.strip(),
                                top_k=top_k,
                                doc_ids=doc_ids,
                            )
                            st.session_state.question_result = {
                                "question": question_value.strip(),
                                "answer": answer,
                                "hits": hits,
                                "doc_ids": doc_ids,
                            }

                            save_analysis_result(
                                analysis_type="question",
                                profile=None,
                                question=question_value.strip(),
                                doc_ids=doc_ids,
                                answer=answer,
                                hits=hits,
                                top_k=top_k,
                            )
                        except Exception as exc:
                            st.session_state.question_result = {
                                "question": question_value.strip(),
                                "answer": f"Fel vid frågesvar: {exc}",
                                "hits": [],
                                "doc_ids": doc_ids,
                            }

        with col2:
            if st.button(
                "🧹 Rensa fråga",
                type="secondary",
                key="clear_question",
            ):
                st.session_state.question_result = None
                st.session_state.question_text = ""
                st.rerun()

        question_result = st.session_state.get("question_result")
        if question_result:
            st.markdown("---")
            st.subheader("❓ Svar")
            st.caption(f"Fråga: {question_result.get('question', '')}")

            st.markdown(question_result.get("answer", ""))

            pdf_data = create_pdf_bytes(
                "Fråga till dokumenten",
                f"Fråga:\n{question_result.get('question', '')}\n\nSvar:\n{question_result.get('answer', '')}",
            )
            filename = _safe_filename(
                f"fraga_till_dokumenten_{datetime.now().strftime('%Y%m%d_%H%M')}"
            )

            st.download_button(
                label="💾 Spara svar som PDF",
                data=pdf_data,
                file_name=filename,
                mime="application/pdf",
                key="dl_question_answer",
            )

            hits = question_result.get("hits", [])
            if hits:
                with st.expander("📄 Visa relevanta utdrag (källor)", expanded=False):
                    for hit_index, hit in enumerate(hits):
                        text = (hit.get("text") or "").replace("\n", " ")
                        snippet = text[:350] + ("…" if len(text) > 350 else "")

                        hit_doc_id = hit["doc_id"]
                        page_no = int(hit["page_no"])
                        name = _doc_name(hit_doc_id)

                        col_left, col_right = st.columns([8, 2])

                        with col_left:
                            st.markdown(f"**📄 {name} – sida {page_no}**  \n{snippet}")

                        with col_right:
                            if name.lower().endswith(".pdf"):
                                if st.button(
                                    f"🖼️ Visa sida {page_no}",
                                    key=f"question_show_{hit_doc_id}_{page_no}_{hit_index}",
                                ):
                                    _set_pdf_preview(
                                        hit_doc_id,
                                        name,
                                        page_no,
                                        query=question_result.get("question", ""),
                                        scale=3.0,
                                    )
            else:
                st.info("Inga relevanta utdrag hittades.")
        else:
            st.info("Skriv en fråga och klicka på 'Ställ fråga' för att visa svar.")


# -------------------------------------------------
# Sida 4 – Sparade analyser
# -------------------------------------------------
# Visar alla sparade analyser och låter användaren öppna, exportera och ta bort dem.
def page_saved_analyses() -> None:
    st.markdown("## 🗂️ Sparade analyser")
    st.caption("Här visas analyser som sparats permanent i databasen.")

    analyses = get_saved_analyses()

    if not analyses:
        st.info("Det finns inga sparade analyser ännu.")
        return

    for item in analyses:
        analysis_id = item["analysis_id"]
        analysis_type = item["analysis_type"]
        type_label = _analysis_type_label(analysis_type)
        profile = item.get("profile")
        question = item.get("question")
        doc_names = item.get("doc_names", [])
        answer = item.get("answer", "")
        hits = item.get("hits", [])
        top_k = item.get("top_k")
        created_at = item.get("created_at", "")

        doc_names_text = ", ".join(doc_names) if doc_names else "Inga dokument"

        st.markdown("<div class='saved-card'>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='saved-type'>{type_label}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div class='saved-meta'><b>Skapad:</b> {created_at}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div class='saved-meta'><b>Dokument:</b> {doc_names_text}</div>",
            unsafe_allow_html=True,
        )

        if profile:
            st.markdown(
                f"<div class='saved-meta'><b>Profil:</b> {profile}</div>",
                unsafe_allow_html=True,
            )

        if question:
            st.markdown(
                f"<div class='saved-meta'><b>Fråga:</b> {question}</div>",
                unsafe_allow_html=True,
            )

        if top_k:
            st.markdown(
                f"<div class='saved-meta'><b>Top K:</b> {top_k}</div>",
                unsafe_allow_html=True,
            )

        col1, col2, col3 = st.columns([2, 2, 2])

        with col1:
            is_open = st.session_state.get("open_saved_analysis") == analysis_id

            if st.button(
                "📂 Öppna",
                key=f"toggle_saved_{analysis_id}",
                type="secondary",
            ):
                if is_open:
                    st.session_state.open_saved_analysis = None
                else:
                    st.session_state.open_saved_analysis = analysis_id

        with col2:
            pdf_title = type_label.replace("🧠 ", "").replace("❓ ", "").replace("📚 ", "").replace("🔀 ", "")
            pdf_body = answer
            if question:
                pdf_body = f"Fråga:\n{question}\n\nSvar:\n{answer}"

            pdf_data = create_pdf_bytes(pdf_title, pdf_body)
            filename = _safe_filename(
                f"sparad_analys_{analysis_type}_{datetime.now().strftime('%Y%m%d_%H%M')}"
            )

            st.download_button(
                label="💾 Spara som PDF",
                data=pdf_data,
                file_name=filename,
                mime="application/pdf",
                key=f"pdf_saved_{analysis_id}",
            )

        with col3:
            if st.button("🗑️ Ta bort", key=f"delete_saved_{analysis_id}", type="secondary"):
                delete_saved_analysis(analysis_id)
                if st.session_state.get("open_saved_analysis") == analysis_id:
                    st.session_state.open_saved_analysis = None
                st.rerun()

        if st.session_state.get("open_saved_analysis") == analysis_id:
            st.markdown("---")
            st.subheader(type_label)

            if question:
                st.caption(f"Fråga: {question}")
            elif profile:
                st.caption(f"Profil: {profile}")

            st.markdown(answer)

            if hits:
                with st.expander("📄 Visa sparade utdrag (källor)", expanded=False):
                    if analysis_type == "compare" and isinstance(hits, dict):
                        for doc_id, doc_hits in hits.items():
                            st.markdown(f"### {_doc_name(doc_id)}")
                            if not doc_hits:
                                st.caption("Inga utdrag för detta dokument.")
                                continue

                            for hit_index, hit in enumerate(doc_hits):
                                text = (hit.get("text") or "").replace("\n", " ")
                                snippet = text[:350] + ("…" if len(text) > 350 else "")
                                page_no = int(hit["page_no"])
                                name = _doc_name(doc_id)

                                col_left, col_right = st.columns([8, 2])

                                with col_left:
                                    st.markdown(f"**Sida {page_no}**  \n{snippet}")

                                with col_right:
                                    if name.lower().endswith(".pdf"):
                                        if st.button(
                                            f"🖼️ Visa sida {page_no}",
                                            key=f"saved_compare_show_{analysis_id}_{doc_id}_{page_no}_{hit_index}",
                                        ):
                                            _set_pdf_preview(doc_id, name, page_no, scale=3.0)
                    elif isinstance(hits, list):
                        for hit_index, hit in enumerate(hits):
                            text = (hit.get("text") or "").replace("\n", " ")
                            snippet = text[:350] + ("…" if len(text) > 350 else "")
                            hit_doc_id = hit.get("doc_id")
                            page_no = int(hit.get("page_no", 1))
                            name = _doc_name(hit_doc_id) if hit_doc_id else "Dokument"

                            col_left, col_right = st.columns([8, 2])

                            with col_left:
                                st.markdown(f"**📄 {name} – sida {page_no}**  \n{snippet}")

                            with col_right:
                                if hit_doc_id and name.lower().endswith(".pdf"):
                                    if st.button(
                                        f"🖼️ Visa sida {page_no}",
                                        key=f"saved_show_{analysis_id}_{hit_doc_id}_{page_no}_{hit_index}",
                                    ):
                                        _set_pdf_preview(hit_doc_id, name, page_no, scale=3.0)

        st.markdown("</div>", unsafe_allow_html=True)


# -------------------------------------------------
# Global PDF-förhandsvisning
# -------------------------------------------------
# Renderar vald PDF-sida som bild under aktuell sida.
def render_pdf_preview_if_any() -> None:
    view_pdf = st.session_state.get("view_pdf")
    if not view_pdf:
        return

    st.markdown("---")

    name = view_pdf["name"]
    page_no = int(view_pdf["page"])
    query = view_pdf.get("query", "")
    scale = float(view_pdf.get("scale", 3.0))
    raw = view_pdf["raw"]

    st.subheader(f"🖼️ Förhandsvisning: {name} – sida {page_no}")

    try:
        png = pdf_page_png_highlight(raw, page_no, query, scale=scale)
        st.image(png, caption=f"{name} – sida {page_no}", width=720)
    except Exception as exc:
        st.error(f"Kunde inte rendera sida {page_no}: {exc}")

    if st.button("Stäng visning", key="close_view_pdf"):
        st.session_state.view_pdf = None


# -------------------------------------------------
# Router
# -------------------------------------------------
if page.startswith("⚙️"):
    page_upload_and_docs()
elif page.startswith("🔍"):
    page_text_search()
elif page.startswith("🧠"):
    page_analysis()
elif page.startswith("🗂️"):
    page_saved_analyses()

render_pdf_preview_if_any()