from pathlib import Path
import time
import threading
import streamlit as st
import inngest
from dotenv import load_dotenv
import os
import requests
 
load_dotenv()

st.set_page_config(page_title="RAG Ingest PDF", page_icon="📄", layout="centered")


# ------------------- INNGEST -------------------
@st.cache_resource
def get_inngest_client() -> inngest.Inngest:
    return inngest.Inngest(app_id="rag_app", is_production=False)


# ------------------- FILE UPLOAD -------------------
def save_uploaded_pdf(file) -> Path:
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(parents=True, exist_ok=True)
    file_path = uploads_dir / file.name
    file_path.write_bytes(file.getbuffer())
    return file_path


async def send_rag_ingest_event(pdf_path: Path) -> None:
    client = get_inngest_client()
    await client.send(
        inngest.Event(
            name="rag/ingest_pdf",
            data={
                "pdf_path": str(pdf_path.resolve()),
                "source_id": pdf_path.name,
            },
        )
    )


st.title("Upload a PDF to Ingest")
uploaded = st.file_uploader("Choose a PDF", type=["pdf"])

if uploaded is not None:
    with st.spinner("Uploading and triggering ingestion..."):
        path = save_uploaded_pdf(uploaded)

        def trigger_ingest(pdf_path):
            import asyncio
            asyncio.run(send_rag_ingest_event(pdf_path))

        threading.Thread(target=trigger_ingest, args=(path,)).start()
        time.sleep(0.3)

    st.success(f"Triggered ingestion for: {path.name}")


# ------------------- LOADER -------------------
def show_loader():
    st.markdown("""
    <style>
    .loader {
      border: 6px solid #1e1e1e;
      border-top: 6px solid #00c6ff;
      border-radius: 50%;
      width: 60px;
      height: 60px;
      animation: spin 1s linear infinite;
      margin: 20px auto;
    }

    @keyframes spin {
      0% { transform: rotate(0deg); }
      100% { transform: rotate(360deg); }
    }

    .loader-text {
      text-align: center;
      font-size: 16px;
      color: #aaa;
      margin-top: 10px;
    }
    </style>

    <div class="loader"></div>
    <div class="loader-text">Thinking... querying your PDFs...</div>
    """, unsafe_allow_html=True)


# ------------------- QUERY -------------------
st.divider()
st.title("Ask a question about your PDFs")


async def send_rag_query_event(question: str, top_k: int) -> str:
    client = get_inngest_client()
    result = await client.send(
        inngest.Event(
            name="rag/query_pdf_ai",
            data={"question": question, "top_k": top_k},
        )
    )
    return result[0]


def _inngest_api_base() -> str:
    return os.getenv("INNGEST_API_BASE", "http://127.0.0.1:8288/v1")


def fetch_runs(event_id: str):
    url = f"{_inngest_api_base()}/events/{event_id}/runs"
    resp = requests.get(url)
    resp.raise_for_status()
    return resp.json().get("data", [])


# ------------------- FORM -------------------
with st.form("rag_query_form"):
    question = st.text_input("Your question")
    top_k = st.number_input("How many chunks to retrieve", 1, 20, 5)
    submitted = st.form_submit_button("Ask")

    if submitted and question.strip():

        # Trigger event
        event_id_container = {}

        def trigger_query():
            import asyncio
            event_id_container["id"] = asyncio.run(
                send_rag_query_event(question.strip(), int(top_k))
            )

        thread = threading.Thread(target=trigger_query)
        thread.start()
        thread.join()

        event_id = event_id_container.get("id")

        if not event_id:
            st.error("Failed to trigger workflow.")

        else:
            loader = st.empty()
            output = {}
            start = time.time()

            while True:
                with loader:
                    show_loader()

                runs = fetch_runs(event_id)

                if runs:
                    run = runs[0]
                    status = run.get("status")

                    if status in ("Completed", "Succeeded", "Success", "Finished"):
                        output = run.get("output", {})
                        loader.empty()
                        break

                    elif status in ("Failed", "Cancelled"):
                        loader.empty()
                        st.error(f"Workflow failed: {status}")
                        break

                if time.time() - start > 120:
                    loader.empty()
                    st.warning("Workflow timed out, try again later.")
                    break

                time.sleep(0.5)

            # ------------------- RESULTS -------------------
            answer = output.get("answer", "")
            sources = output.get("sources", [])

            st.subheader("Answer")
            st.write(answer or "(No answer)")

            if sources:
                st.caption("Sources")
                for s in sources:
                    st.write(f"- {s}")