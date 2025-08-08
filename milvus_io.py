from typing import List, Dict, Any
from pymilvus import MilvusClient
from dataclasses import dataclass

@dataclass
class MilvusConf:
    uri: str | None
    token: str | None
    db_file: str
    collection_name: str

class MilvusIO:
    def __init__(self, conf: MilvusConf, dim: int):
        if conf.uri:
            self.client = MilvusClient(uri=conf.uri, token=conf.token)
        else:
            self.client = MilvusClient(uri=conf.db_file)
        self.collection = conf.collection_name
        self.dim = dim
        self._ensure_collection()

    def _ensure_collection(self):
        if self.client.has_collection(self.collection):
            return
        self.client.create_collection({
            "collection_name": self.collection,
            "dimension": self.dim,
            "auto_id": True,
            "metric_type": "COSINE"
        })
        self.client.create_index(
            collection_name=self.collection,
            index_params={"metric_type":"COSINE","index_type":"AUTOINDEX"}
        )

    def clear(self):
        if self.client.has_collection(self.collection):
            self.client.drop_collection(self.collection)
        self._ensure_collection()

    def insert(self, embeddings: list[list[float]], metadatas: List[Dict[str, Any]]):
        rows = []
        for vec, meta in zip(embeddings, metadatas):
            rows.append({"vector": vec, **meta})
        self.client.insert(collection_name=self.collection, data=rows)

    def search(self, query_embeddings: list[list[float]], k: int = 8) -> List[List[Dict[str, Any]]]:
        res = self.client.search(
            collection_name=self.collection,
            data=query_embeddings,
            limit=k,
            output_fields=["text","source","chunk_id","start","end"]
        )
        results = []
        for hits in res:
            out = []
            for h in hits:
                row = h.get("entity", {})
                score = h.get("distance", 0.0)
                row["score"] = 1 - score
                out.append(row)
            results.append(out)
        return results
