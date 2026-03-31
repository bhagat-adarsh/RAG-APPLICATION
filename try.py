from sentence_transformers import SentenceTransformer
model = sentence_transformers("all-miniLM-L6-v2", device = "cpu")
embedding = model.encode("hello world")

print(embedding)
 