"""HTTP client for Endee vector database API."""

import os
import requests
import msgpack
from typing import Optional, List, Dict, Any, Union
from dataclasses import dataclass


@dataclass
class SearchResult:
    """Represents a single search result from Endee."""
    id: str
    score: float
    vector: Optional[List[float]] = None


class EndeeClient:
    """HTTP client for Endee vector database."""
    
    def __init__(
        self,
        host: Optional[str] = None,
        auth_token: Optional[str] = None
    ):
        self.host = host or os.getenv("ENDEE_HOST", "http://localhost:8080")
        self.auth_token = auth_token or os.getenv("ENDEE_AUTH_TOKEN", "")
        self.base_url = f"{self.host.rstrip('/')}/api/v1"
        
    def _headers(self, content_type: str = "application/json") -> Dict[str, str]:
        """Build request headers."""
        headers = {"Content-Type": content_type}
        if self.auth_token:
            headers["Authorization"] = self.auth_token
        return headers
    
    def _handle_response(self, response: requests.Response) -> Any:
        """Handle API response and raise exceptions for errors."""
        if response.status_code >= 400:
            try:
                error = response.json().get("error", response.text)
            except:
                error = response.text
            raise Exception(f"Endee API error ({response.status_code}): {error}")
        return response
    
    def health_check(self) -> bool:
        """Check if Endee server is healthy."""
        try:
            response = requests.get(f"{self.base_url}/health", timeout=5)
            return response.status_code == 200
        except requests.exceptions.RequestException:
            return False
    
    def create_index(
        self,
        index_name: str,
        dimension: int,
        space_type: str = "cosine",
        M: int = 16,
        ef_con: int = 200,
        precision: str = "float32"
    ) -> bool:
        payload = {
            "index_name": index_name,
            "dim": dimension,
            "space_type": space_type,
            "M": M,
            "ef_con": ef_con,
            "precision": precision
        }
        
        response = requests.post(
            f"{self.base_url}/index/create",
            json=payload,
            headers=self._headers()
        )
        self._handle_response(response)
        return True
    
    def list_indexes(self) -> List[Dict[str, Any]]:
        """List all indexes for the current user."""
        response = requests.get(
            f"{self.base_url}/index/list",
            headers=self._headers()
        )
        self._handle_response(response)
        return response.json().get("indexes", [])
    
    def delete_index(self, index_name: str) -> bool:
        """Delete an index."""
        response = requests.delete(
            f"{self.base_url}/index/{index_name}/delete",
            headers=self._headers()
        )
        self._handle_response(response)
        return True
    
    def index_exists(self, index_name: str) -> bool:
        """Check if an index exists."""
        indexes = self.list_indexes()
        return any(idx.get("name") == index_name for idx in indexes)
    
    def insert_vectors(
        self,
        index_name: str,
        vectors: List[Dict[str, Any]],
        use_msgpack: bool = True
    ) -> bool:
        if use_msgpack:
            data = msgpack.packb(vectors)
            headers = self._headers("application/msgpack")
            response = requests.post(
                f"{self.base_url}/index/{index_name}/vector/insert",
                data=data,
                headers=headers
            )
        else:
            response = requests.post(
                f"{self.base_url}/index/{index_name}/vector/insert",
                json=vectors,
                headers=self._headers()
            )
        
        self._handle_response(response)
        return True
    
    def get_vector(self, index_name: str, vector_id: str) -> Optional[Dict[str, Any]]:
        """Get a vector by ID."""
        response = requests.post(
            f"{self.base_url}/index/{index_name}/vector/get",
            json={"id": vector_id},
            headers=self._headers()
        )
        
        if response.status_code == 404:
            return None
            
        self._handle_response(response)
        
        if response.headers.get("Content-Type") == "application/msgpack":
            return msgpack.unpackb(response.content, raw=False)
        return response.json()
    
    def delete_vector(self, index_name: str, vector_id: str) -> bool:
        """Delete a vector by ID."""
        response = requests.delete(
            f"{self.base_url}/index/{index_name}/vector/{vector_id}/delete",
            headers=self._headers()
        )
        self._handle_response(response)
        return True
    
    def search(
        self,
        index_name: str,
        query_vector: List[float],
        k: int = 10,
        ef: Optional[int] = None,
        include_vectors: bool = False,
        filter: Optional[str] = None
    ) -> List[SearchResult]:
        payload = {
            "vector": query_vector,
            "k": k,
            "include_vectors": include_vectors
        }
        
        if ef:
            payload["ef"] = ef
        if filter:
            payload["filter"] = filter
            
        response = requests.post(
            f"{self.base_url}/index/{index_name}/search",
            json=payload,
            headers=self._headers()
        )
        
        self._handle_response(response)
        
        if response.headers.get("Content-Type") == "application/msgpack":
            data = msgpack.unpackb(response.content, raw=False)
        else:
            data = response.json()
        
        results = []
        if isinstance(data, list):
            # Response format: [[score, id, ...], [score, id, ...], ...]
            for item in data:
                if isinstance(item, list) and len(item) >= 2:
                    score = float(item[0])
                    id_ = str(item[1])
                    results.append(SearchResult(id=id_, score=score, vector=None))
        elif isinstance(data, dict):
            ids = data.get("ids", [])
            scores = data.get("scores", [])
            vectors = data.get("vectors", [])
            
            for i, (id_, score) in enumerate(zip(ids, scores)):
                vec = vectors[i] if include_vectors and i < len(vectors) else None
                results.append(SearchResult(id=str(id_), score=float(score), vector=vec))
        
        return results
    
    def insert_batch(
        self,
        index_name: str,
        ids: List[str],
        vectors: List[List[float]],
        batch_size: int = 100
    ) -> int:
        total = 0
        for i in range(0, len(ids), batch_size):
            batch_ids = ids[i:i + batch_size]
            batch_vectors = vectors[i:i + batch_size]
            
            vector_objs = [
                {"id": id_, "vector": vec}
                for id_, vec in zip(batch_ids, batch_vectors)
            ]
            
            self.insert_vectors(index_name, vector_objs)
            total += len(batch_ids)
        
        return total


def get_client() -> EndeeClient:
    """Create an EndeeClient with default configuration from environment."""
    return EndeeClient()


if __name__ == "__main__":
    client = EndeeClient()
    if client.health_check():
        print("✅ Endee is healthy!")
        print(f"📋 Indexes: {client.list_indexes()}")
    else:
        print("❌ Endee is not reachable. Make sure it's running on http://localhost:8080")
