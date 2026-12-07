import sys
from unittest.mock import MagicMock

sys.modules["google"] = MagicMock()
sys.modules["PIL"] = MagicMock()

for mod in ["sentence_transformers", "chromadb", "rank_bm25", "fitz", "pymupdf", "pytesseract", "PIL.Image", "google.genai"]:
    sys.modules[mod] = MagicMock()