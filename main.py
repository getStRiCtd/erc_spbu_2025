import argparse
import logging
from pathlib import Path
from pyprojroot import here

from src.pipeline import Pipeline
from src.config import RunConfig
from src.logger import setup_logging, get_logger

logger = get_logger(__name__)

max_nst_o3m_config = RunConfig(
    use_serialized_tables=False,
    parent_document_retrieval=True,
    llm_reranking=True,
    parallel_requests=25,
    submission_name="Demidenko_V0",
    pipeline_details="Custom pdf parsing + vDB + Router + Parent Document Retrieval + SO CoT; llm = o4-mini",
    answering_model="o4-mini",
    config_suffix="_max_nst_o3m",
    embedding_backend="sentence-transformers",
    embedding_model="Qwen/Qwen3-Embedding-0.6B",
    use_flash_attention=False,
)

CONFIGS = {
    "max_nst_o3m": max_nst_o3m_config,
}

def main():
    parser = argparse.ArgumentParser(description="Run the RAG pipeline.")
    parser.add_argument("--config", type=str, default="max_nst_o3m", choices=CONFIGS.keys(), help="Configuration to use.")
    parser.add_argument("--steps", nargs="+", default=["all"], choices=["parse", "serialize", "merge", "markdown", "chunk", "vectordb", "questions", "all"], help="Pipeline steps to run.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"], help="Logging level.")
    
    args = parser.parse_args()
    
    setup_logging(log_level=getattr(logging, args.log_level))
    
    config = CONFIGS[args.config]
    root_path = here() / "data"
    
    logger.info(f"Initializing pipeline with config: {args.config}")
    pipeline = Pipeline(root_path, run_config=config)
    
    if "all" in args.steps:
            logger.info("Running default pipeline steps (Vector DB creation -> Question Processing)")
            pipeline.create_vector_dbs()
            pipeline.process_questions()
    else:
        if "parse" in args.steps:
            pipeline.parse_pdf_reports(parallel=True)
        if "serialize" in args.steps:
            pipeline.serialize_tables()
        if "merge" in args.steps:
            pipeline.merge_reports()
        if "markdown" in args.steps:
            pipeline.export_reports_to_markdown()
        if "chunk" in args.steps:
            pipeline.chunk_reports()
        if "vectordb" in args.steps:
            pipeline.create_vector_dbs()
        if "questions" in args.steps:
            pipeline.process_questions()

if __name__ == "__main__":
    main()
