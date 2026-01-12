Pooled from https://github.com/IlyaRice/RAG-Challenge-2 <br>
Update embedder to Qwen-Embeddings-0.6B
Use IBM granite Docling to parse pdf
Switch model to o4-mini

```bash
uv venv
uv init 
uv sync
```

```python


# Run the full default pipeline (Vector DB -> Questions)
python main.py --config max_nst_o3m --steps all

# Run specific steps
python main.py --config max_nst_o3m --steps parse serialize

# Run with different logging level
python main.py --steps vectordb --log-level DEBUG
```