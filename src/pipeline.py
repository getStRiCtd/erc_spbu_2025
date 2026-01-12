import json
from pathlib import Path

import pandas as pd
from pyprojroot import here

from src.config import PipelinePaths, RunConfig
from src.ingestion import BM25Ingestor, VectorDBIngestor
from src.logger import get_logger, setup_logging
from src.parsed_reports_merging import PageTextPreparation
from src.pdf_parsing import PDFParser
from src.questions_processing import QuestionsProcessor
from src.tables_serialization import TableSerializer
from src.text_splitter import TextSplitter

logger = get_logger(__name__)

class Pipeline:
    def __init__(self, root_path: Path, subset_name: str = "subset.csv", questions_file_name: str = "questions.json", pdf_reports_dir_name: str = "pdf_reports", run_config: RunConfig = RunConfig()):
        self.run_config = run_config
        self.paths = PipelinePaths.from_root(
            root_path=root_path,
            run_config=run_config,
            subset_name=subset_name,
            questions_file_name=questions_file_name,
            pdf_reports_dir_name=pdf_reports_dir_name
        )
        self._convert_json_to_csv_if_needed()

    def _convert_json_to_csv_if_needed(self):
        """
        Checks if subset.json exists in root dir and subset.csv is absent.
        If so, converts the JSON to CSV format.
        """
        json_path = self.paths.root_path / "subset.json"
        csv_path = self.paths.root_path / "subset.csv"
        
        if json_path.exists() and not csv_path.exists():
            try:
                with open(json_path, 'r') as f:
                    data = json.load(f)
                
                df = pd.DataFrame(data)
                df.to_csv(csv_path, index=False)
                logger.info(f"Successfully converted {json_path} to {csv_path}")
                
            except Exception as e:
                logger.error(f"Error converting JSON to CSV: {str(e)}")

    @staticmethod
    def download_docling_models(): 
        """
        Downloads Docling models by running a dummy parse.
        """
        logger.info("Downloading Docling models...")
        try:
            parser = PDFParser(output_dir=here())
            dummy_pdf = here() / "src/dummy_report.pdf"
            if dummy_pdf.exists():
                parser.parse_and_export(input_doc_paths=[dummy_pdf])
                logger.info("Docling models downloaded/verified.")
            else:
                logger.warning(f"Dummy report not found at {dummy_pdf}, skipping model download trigger.")
        except Exception as e:
            logger.error(f"Error downloading docling models: {e}")

    def parse_pdf_reports_sequential(self):
        """Parse PDF reports sequentially."""
        logger.info("Starting sequential PDF parsing...")
        
        pdf_parser = PDFParser(
            output_dir=self.paths.parsed_reports_path,
            csv_metadata_path=self.paths.subset_path
        )
        pdf_parser.debug_data_path = self.paths.parsed_reports_debug_path
            
        pdf_parser.parse_and_export(doc_dir=self.paths.pdf_reports_dir)
        logger.info(f"PDF reports parsed and saved to {self.paths.parsed_reports_path}")

    def parse_pdf_reports_parallel(self, chunk_size: int = 2, max_workers: int = 10):
        """Parse PDF reports in parallel using multiple processes.
        
        Args:
            chunk_size: Number of PDFs to process in each worker
            max_workers: Number of parallel worker processes to use
        """
        logger.info(f"Starting parallel PDF parsing (workers={max_workers}, chunk_size={chunk_size})...")
        
        pdf_parser = PDFParser(
            output_dir=self.paths.parsed_reports_path,
            csv_metadata_path=self.paths.subset_path
        )
        pdf_parser.debug_data_path = self.paths.parsed_reports_debug_path

        input_doc_paths = list(self.paths.pdf_reports_dir.glob("*.pdf"))
        
        pdf_parser.parse_and_export_parallel(
            input_doc_paths=input_doc_paths,
            optimal_workers=max_workers,
            chunk_size=chunk_size
        )
        logger.info(f"PDF reports parsed and saved to {self.paths.parsed_reports_path}")

    def serialize_tables(self, max_workers: int = 10):
        """Process tables in files using parallel threading"""
        logger.info("Starting table serialization...")
        serializer = TableSerializer()
        serializer.process_directory_parallel(
            self.paths.parsed_reports_path,
            max_workers=max_workers
        )

    def merge_reports(self):
        """Merge complex JSON reports into a simpler structure with a list of pages."""
        logger.info("Merging reports...")
        ptp = PageTextPreparation(use_serialized_tables=self.run_config.use_serialized_tables)
        _ = ptp.process_reports(
            reports_dir=self.paths.parsed_reports_path,
            output_dir=self.paths.merged_reports_path
        )
        logger.info(f"Reports saved to {self.paths.merged_reports_path}")

    def export_reports_to_markdown(self):
        """Export processed reports to markdown format for review."""
        logger.info("Exporting reports to markdown...")
        ptp = PageTextPreparation(use_serialized_tables=self.run_config.use_serialized_tables)
        ptp.export_to_markdown(
            reports_dir=self.paths.parsed_reports_path,
            output_dir=self.paths.reports_markdown_path
        )
        logger.info(f"Reports saved to {self.paths.reports_markdown_path}")

    def chunk_reports(self, include_serialized_tables: bool = False):
        """Split processed reports into smaller chunks for better processing."""
        logger.info("Chunking reports...")
        text_splitter = TextSplitter()
        
        serialized_tables_dir = None
        if include_serialized_tables:
            serialized_tables_dir = self.paths.parsed_reports_path
        
        text_splitter.split_all_reports(
            self.paths.merged_reports_path,
            self.paths.documents_dir,
            serialized_tables_dir
        )
        logger.info(f"Chunked reports saved to {self.paths.documents_dir}")

    def create_vector_dbs(self):
        """Create vector databases from chunked reports."""
        logger.info("Creating vector databases...")
        input_dir = self.paths.documents_dir
        output_dir = self.paths.vector_db_dir
        
        vdb_ingestor = VectorDBIngestor(
            embedding_backend=self.run_config.embedding_backend,
            embedding_model=self.run_config.embedding_model,
            use_flash_attention=self.run_config.use_flash_attention,
        )
        vdb_ingestor.process_reports(input_dir, output_dir)
        logger.info(f"Vector databases created in {output_dir}")
    
    def create_bm25_db(self):
        """Create BM25 database from chunked reports."""
        logger.info("Creating BM25 database...")
        input_dir = self.paths.documents_dir
        output_file = self.paths.bm25_db_path
        
        bm25_ingestor = BM25Ingestor()
        bm25_ingestor.process_reports(input_dir, output_file)
        logger.info(f"BM25 database created at {output_file}")
    
    def parse_pdf_reports(self, parallel: bool = True, chunk_size: int = 2, max_workers: int = 10):
        if parallel:
            self.parse_pdf_reports_parallel(chunk_size=chunk_size, max_workers=max_workers)
        else:
            self.parse_pdf_reports_sequential()
    
    def process_parsed_reports(self):
        """Process already parsed PDF reports through the pipeline:
        1. Merge to simpler JSON structure
        2. Export to markdown
        3. Chunk the reports
        4. Create vector databases
        """
        logger.info("Starting reports processing pipeline...")
        
        logger.info("Step 1: Merging reports...")
        self.merge_reports()
        
        logger.info("Step 2: Exporting reports to markdown...")
        self.export_reports_to_markdown()
        
        logger.info("Step 3: Chunking reports...")
        self.chunk_reports()
        
        logger.info("Step 4: Creating vector databases...")
        self.create_vector_dbs()
        
        logger.info("Reports processing pipeline completed successfully!")
        
    def _get_next_available_filename(self, base_path: Path) -> Path:
        """
        Returns the next available filename by adding a numbered suffix if the file exists.
        Example: If answers.json exists, returns answers_01.json, etc.
        """
        if not base_path.exists():
            return base_path
            
        stem = base_path.stem
        suffix = base_path.suffix
        parent = base_path.parent
        
        counter = 1
        while True:
            new_filename = f"{stem}_{counter:02d}{suffix}"
            new_path = parent / new_filename
            
            if not new_path.exists():
                return new_path
            counter += 1

    def process_questions(self):
        """Process questions using the configured pipeline."""
        logger.info("Starting questions processing...")
        processor = QuestionsProcessor(
            vector_db_dir=self.paths.vector_db_dir,
            documents_dir=self.paths.documents_dir,
            questions_file_path=self.paths.questions_file_path,
            new_challenge_pipeline=True,
            subset_path=self.paths.subset_path,
            parent_document_retrieval=self.run_config.parent_document_retrieval,
            llm_reranking=self.run_config.llm_reranking,
            llm_reranking_sample_size=self.run_config.llm_reranking_sample_size,
            top_n_retrieval=self.run_config.top_n_retrieval,
            parallel_requests=self.run_config.parallel_requests,
            api_provider=self.run_config.api_provider,
            answering_model=self.run_config.answering_model,
            full_context=self.run_config.full_context,
            embedding_backend=self.run_config.embedding_backend,
            embedding_model=self.run_config.embedding_model,
            use_flash_attention=self.run_config.use_flash_attention,
        )
        
        output_path = self._get_next_available_filename(self.paths.answers_file_path)
        
        _ = processor.process_all_questions(
            output_path=output_path,
            submission_file=self.run_config.submission_file,
            team_email=self.run_config.team_email,
            submission_name=self.run_config.submission_name,
            pipeline_details=self.run_config.pipeline_details
        )
        logger.info(f"Answers saved to {output_path}")