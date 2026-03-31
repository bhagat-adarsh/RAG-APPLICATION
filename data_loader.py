from sentence_transformers import SentenceTransformer
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter

  
'''
so we are going to load out pdf but that might be too long maybe say its a 1000 pages now we cant just embeed the entrie pdf,
and by embeed here we mean effectively converting it into Vector so that we can store it in the database,
so we are gonna chunk it:;i.e;breaking it down into smaller pieces and then embeed those smaller pieces and the size of the pices is relevant here
we dont wana neither two small or neither   too much of data

'''
#Sentence sembedding here is simply vector representing the sentence kind of mapping any sentence in form of a vector
 
model = SentenceTransformer("BAAI/bge-small-en-v1.5")
EMBED_DIM = 384#dimensions
splitter = SentenceSplitter(
    chunk_size=1000,
    chunk_overlap =200
)


def load_and_chunk_pdf(path: str):
    docs = PDFReader().load_data(file=path)
    texts = [d.text for d in docs if getattr(d, "text", None)]

    chunks = []
    for t in texts:
        chunks.extend(splitter.split_text(t))

    return chunks

def embed_texts(texts: list[str]) -> list[list[float]]:
    #tokenisations takes place --> token embedding --> Tranfromer Encoder(when passed through it helps the model understand context relationships)--..
    #..-->now contextual token embedding (now each token contains context-aware imformation) --..
    #..-->Pooling Layer now a sentence_vector is formed where we find the average off all (sentnce_vector={token1+token2+token3}/3)..--
    #..-->then use the special [CLS] token embedding 
    #classification token[CLS] then --> the Sentence Transformer models use mean pooling
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True
        )
        
    return embeddings.tolist()