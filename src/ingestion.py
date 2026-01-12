import json
import pickle
from pathlib import Path
from typing import List, Union

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from tenacity import retry, stop_after_attempt, wait_fixed
from tqdm import tqdm

from src.embeddings import BaseEmbedder, build_embedder
from src.logger import get_logger

logger = get_logger(__name__)


class BM25Ingestor:
    def __init__(self):
        pass

    def create_bm25_index(self, chunks: List[str]) -> BM25Okapi:
        """Create a BM25 index from a list of text chunks."""
        tokenized_chunks = [chunk.split() for chunk in chunks]
        return BM25Okapi(tokenized_chunks)
    
    def process_reports(self, all_reports_dir: Path, output_dir: Path):
        """Process all reports and save individual BM25 indices.
        
        Args:
            all_reports_dir (Path): Directory containing the JSON report files
            output_dir (Path): Directory where to save the BM25 indices
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        all_report_paths = list(all_reports_dir.glob("*.json"))
        logger.info(f"Found {len(all_report_paths)} reports for BM25 processing.")

        for report_path in tqdm(all_report_paths, desc="Processing reports for BM25"):
            try:
                with open(report_path, 'r', encoding='utf-8') as f:
                    report_data = json.load(f)
                    
                text_chunks = [chunk['text'] for chunk in report_data['content']['chunks']]
                bm25_index = self.create_bm25_index(text_chunks)
                
                sha1_name = report_data["metainfo"]["sha1_name"]
                output_file = output_dir / f"{sha1_name}.pkl"
                with open(output_file, 'wb') as f:
                    pickle.dump(bm25_index, f)
            except Exception as e:
                logger.error(f"Error processing BM25 for {report_path}: {e}")
                
        logger.info(f"Processed {len(all_report_paths)} reports for BM25")

class VectorDBIngestor:
    def __init__(self, embedding_backend: str = "openai", embedding_model: str = "text-embedding-3-large", use_flash_attention: bool = False):
        self.embedding_backend = embedding_backend
        self.embedding_model = embedding_model
        self.use_flash_attention = use_flash_attention
        self.embedder: BaseEmbedder = build_embedder(
            backend=self.embedding_backend,
            model=self.embedding_model,
            use_flash_attention=self.use_flash_attention,
        )

    @retry(wait=wait_fixed(20), stop=stop_after_attempt(2))
    def _get_embeddings(self, text: Union[str, List[str]]) -> List[float]:
        if isinstance(text, str) and not text.strip():
            raise ValueError("Input text cannot be an empty string.")
        
        if isinstance(text, list):
            batch_size = 32
            embeddings = []
            for i in range(0, len(text), batch_size):
                batch = text[i:i + batch_size]
                embeddings.extend(self.embedder.embed(batch))
            return embeddings
        else:
             return self.embedder.embed(text)

    def _create_vector_db(self, embeddings: List[float]):
        embeddings_array = np.array(embeddings, dtype=np.float32)
        dimension = len(embeddings[0])
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings_array)
        return index
    
    def _process_report(self, report: dict):
        text_chunks = [chunk['text'] for chunk in report['content']['chunks']]
        embeddings = self._get_embeddings(text_chunks)
        index = self._create_vector_db(embeddings)
        return index

    def process_reports(self, all_reports_dir: Path, output_dir: Path):
        all_report_paths = list(all_reports_dir.glob("*.json"))
        output_dir.mkdir(parents=True, exist_ok=True)

        for report_path in tqdm(all_report_paths, desc="Processing reports for VectorDB"):
            try:
                with open(report_path, 'r', encoding='utf-8') as file:
                    report_data = json.load(file)
                index = self._process_report(report_data)
                sha1_name = report_data["metainfo"]["sha1_name"]
                faiss_file_path = output_dir / f"{sha1_name}.faiss"
                faiss.write_index(index, str(faiss_file_path))
            except Exception as e:
                logger.error(f"Error processing VectorDB for {report_path}: {e}")

        logger.info(f"Processed {len(all_report_paths)} reports (VectorDB)")