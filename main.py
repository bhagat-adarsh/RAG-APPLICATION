#PDF RAG APPlication
import traceback
import logging
from fastapi import FastAPI
import inngest
import inngest.fast_api
import uuid
import os 
import datetime   
from dotenv import load_dotenv
from inngest.experimental import ai
load_dotenv()
 
from data_loader import load_and_chunk_pdf, embed_texts
from vector_db import QdrantStorage
from custom_types import RAGQueryResult, RAGSearchResult, RAGUpsertResult, RAGChunkAndSrc


inngest_client = inngest.Inngest(
    app_id="rag_app",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer()
)

#inngest function 
@inngest_client.create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf")
    #when someon triggers this event may it be someone through the UI of the app or inngest the @inngset function will run
)

async def rag_inngest_pdf(ctx: inngest.Context):
    #we get the context of the event like parameters data or anything...
    def _load(ctx: inngest.Context) -> RAGChunkAndSrc:
        pdf_path = ctx.event.data["pdf_path"]
        source_id = ctx.event.data.get("source_id", pdf_path)
        chunks = load_and_chunk_pdf(pdf_path)
        return RAGChunkAndSrc(chunks=chunks, source_id = source_id)

    def _upsert(chunks_and_src: RAGChunkAndSrc) ->RAGUpsertResult:
        chunks = chunks_and_src.chunks
        source_id = chunks_and_src.source_id
        vecs = embed_texts(chunks)
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}")) for i in range(len(chunks))]
        payloads = [{"source": source_id, "text": chunks[i]} for i in range(len(chunks))]
        QdrantStorage().upsert(ids, vecs, payloads)
        return RAGUpsertResult(ingested=len(chunks))


    chunks_and_src = await ctx.step.run("load-and-chunk",lambda: _load(ctx), output_type =RAGChunkAndSrc)
    ingested = await ctx.step.run("embed-and-upsert",lambda: _upsert(chunks_and_src),output_type=RAGUpsertResult)
    return ingested.model_dump()

#querrying our PDF
@inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger = inngest.TriggerEvent(event="rag/query_pdf_ai")
    )



async def rag_query_pdf_ai(ctx: inngest.Context):
    try:
        def _search(question: str, top_k: int = 5):#embeding the query asked by the user and searching for in the VEctor DB
            from data_loader import embed_texts
            query_vec = embed_texts([question])[0]
            store = QdrantStorage()
            found = store.search(query_vec, top_k)
            return RAGSearchResult(contexts=found["contexts"], sources=found["sources"])


        question = ctx.event.data["question"]
        top_k = int(ctx.event.data.get("top_k", 5))

        found = await ctx.step.run("embed-and-search", lambda: _search(question, top_k), output_type=RAGSearchResult)


        context_block = "\n\n".join(f"- {c}" for c in found.contexts)
        user_content = (
            "Use the following context to answer the question.\n\n"
            f"Context:\n{context_block}\n\n"
            f"Question: {question}\n"
            "Answer concisely using the context above."
            )

        adapter = ai.google.Adapter(
            auth_key=os.getenv("GOOGLE_API_KEY"),  
            model="models/gemini-2.5-flash",
            temperature=0.2
        )

        res = await ctx.step.ai.infer(
            "llm-answer",
            adapter=adapter,  
            body={
                "max_output_tokens": 1024,
                "messages": [
                    {"author": "system", "content": "You answer using only the provided context."},
                    {"author": "user", "content": user_content}
                ]
            }
        )
        answer = res["candidates"][0]["content"].strip()


        return {"answer":answer, "sources": found.sources, "num_contexts": len(found.contexts)}
    except Exception as e:
        print("ERROR:", e)
        traceback.print_exc()
        raise e

        
app = FastAPI()

app = inngest.fast_api.serve(
    app,
    inngest_client,
    [rag_inngest_pdf, rag_query_pdf_ai]
)