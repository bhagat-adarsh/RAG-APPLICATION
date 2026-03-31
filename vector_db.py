from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from qdrant_client.models import Filter

class QdrantStorage:
	def __init__(self, url="http://localhost:6333",collection="docs", dim=384):
		self.client = QdrantClient(url=url, timeout=30)
		self.collection = collection
		if not self.client.collection_exists(self.collection):
			self.client.create_collection(
				collection_name=self.collection,
				vectors_config=VectorParams(size=dim, distance=Distance.COSINE),#algorithm for calculating the distance between these vectors
				)

	def upsert(self, ids, vectors, payloads):#it just means insert an update nothign much
		points = [PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i]) for i in range(len(ids))]
		self.client.upsert(
			collection_name=self.collection,
    		points=points
    		)
		
		#payloads are the data that can be read by human basically the vectorized data in a readable form 
	
	def search(self, query_vector, top_k: int = 5):  #searching for vectors
        results = self.client.search(
            collection_name=self.collection,
            query_vector=query_vector,
            limit=top_k
        )

        contexts = []
        sources = set()

        for r in results:
            payload = r.payload or {}
            text = payload.get("text", "")
            source = payload.get("source", "")

            if text:
                contexts.append(text)
                sources.add(source)

        return {
            "contexts": contexts,
            "sources": list(sources)
        }