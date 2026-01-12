from pathlib import Path
from typing import Optional, Literal
from pydantic import BaseModel, Field, ConfigDict

class RunConfig(BaseModel):
    use_serialized_tables: bool = False
    parent_document_retrieval: bool = False
    use_vector_dbs: bool = True
    use_bm25_db: bool = False
    llm_reranking: bool = False
    llm_reranking_sample_size: int = 30
    top_n_retrieval: int = 10
    parallel_requests: int = 10
    team_email: str = Field(default="79250515615@yandex.com")
    submission_name: str = "Ilia_Ris vDB + SO CoT"
    pipeline_details: str = ""
    submission_file: bool = True
    full_context: bool = False
    api_provider: str = "openai"
    answering_model: str = "gpt-4o-mini-2024-07-18" 
    config_suffix: str = ""
    embedding_backend: Literal["openai", "sentence-transformers"] = "sentence-transformers"
    embedding_model: str = "text-embedding-3-large"
    use_flash_attention: bool = False

    model_config = ConfigDict(extra='ignore')

class PipelinePaths(BaseModel):
    root_path: Path
    subset_path: Optional[Path] = None
    questions_file_path: Path
    pdf_reports_dir: Path
    answers_file_path: Path
    debug_data_path: Path
    databases_path: Path
    vector_db_dir: Path
    documents_dir: Path
    bm25_db_path: Path
    parsed_reports_path: Path
    parsed_reports_debug_path: Path
    merged_reports_path: Path
    reports_markdown_path: Path

    @classmethod
    def from_root(cls, root_path: Path, run_config: RunConfig, subset_name: str = "subset.csv", questions_file_name: str = "questions.json", pdf_reports_dir_name: str = "pdf_reports") -> "PipelinePaths":
        suffix = "_ser_tab" if run_config.use_serialized_tables else ""
        
        questions_file_path = root_path / questions_file_name
        pdf_reports_dir = root_path / pdf_reports_dir_name
        
        answers_file_path = root_path / f"answers{run_config.config_suffix}.json"       
        debug_data_path = root_path / "debug_data"
        databases_path = root_path / f"databases{suffix}"
        
        vector_db_dir = databases_path / "vector_dbs"
        documents_dir = databases_path / "chunked_reports"
        bm25_db_path = databases_path / "bm25_dbs"

        parsed_reports_dirname = "01_parsed_reports"
        parsed_reports_debug_dirname = "01_parsed_reports_debug"
        merged_reports_dirname = f"02_merged_reports{suffix}"
        reports_markdown_dirname = f"03_reports_markdown{suffix}"

        parsed_reports_path = debug_data_path / parsed_reports_dirname
        parsed_reports_debug_path = debug_data_path / parsed_reports_debug_dirname
        merged_reports_path = debug_data_path / merged_reports_dirname
        reports_markdown_path = debug_data_path / reports_markdown_dirname
        
        # Determine subset path if it exists
        subset_path = root_path / subset_name
        
        return cls(
            root_path=root_path,
            subset_path=subset_path,
            questions_file_path=questions_file_path,
            pdf_reports_dir=pdf_reports_dir,
            answers_file_path=answers_file_path,
            debug_data_path=debug_data_path,
            databases_path=databases_path,
            vector_db_dir=vector_db_dir,
            documents_dir=documents_dir,
            bm25_db_path=bm25_db_path,
            parsed_reports_path=parsed_reports_path,
            parsed_reports_debug_path=parsed_reports_debug_path,
            merged_reports_path=merged_reports_path,
            reports_markdown_path=reports_markdown_path
        )
