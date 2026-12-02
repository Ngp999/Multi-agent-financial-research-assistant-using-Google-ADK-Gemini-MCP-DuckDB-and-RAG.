# Document Chunking – FinSight Agent

## 1. Objective

The objective of document chunking is to divide large financial documents (SEC 10-K annual reports) into smaller, meaningful text segments called chunks.

Instead of passing the entire annual report to an LLM, we retrieve only the relevant chunks based on the user's query.

This helps to:
- Reduce the amount of irrelevant context sent to the LLM.
- Improve retrieval relevance.
- Manage LLM context window limitations.
- Preserve source information for citations.
- Reduce unnecessary token usage.

## 2. Input Documents

The input documents are SEC 10-K annual reports from five companies:

- Apple (AAPL)
- Microsoft (MSFT)
- Alphabet (GOOGL)
- Amazon (AMZN)
- NVIDIA (NVDA)

Each PDF is processed independently.

## 3. Section-Based Extraction

A 10-K annual report contains multiple sections. Rather than chunking the entire document, we initially focus on four important sections.

| Item | Section | Purpose |
|---|---|---|
| Item 1 | Business | Understand company operations and business model |
| Item 1A | Risk Factors | Identify business and operational risks |
| Item 7 | MD&A | Understand management's financial analysis |
| Item 7A | Market Risk | Identify market-related risks |

These sections are defined using a Python dictionary:

```python
TARGET_ITEMS = {
    "1": "Business",
    "1A": "Risk Factors",
    "7": "MD&A",
    "7A": "Market Risk",
}
```

A regular expression is used to identify section headings in the extracted PDF text.

Only sections matching the configured target items are selected.

**Note:** This is an initial MVP scope. Additional sections can be included based on future requirements.

## 4. PDF Text Extraction

The `pypdf` library is used to extract text from PDF documents.

```python
from pypdf import PdfReader

def read_pages(path):
    reader = PdfReader(path)
    pages = [(p.extract_text() or "") for p in reader.pages]
    return pages
```

Text is extracted page by page rather than extracting the entire document as one string.

This helps preserve page-level information for later source attribution.

### Text Cleaning

PDF extraction can contain repeated headers, footers and page numbers.

To improve text quality:

- Repeated lines are identified across pages.
- Digits are normalized to detect recurring patterns.
- Standalone page numbers are removed.
- Repeated short headers and footers are filtered.

The `Counter` class is used to count recurring lines, while regular expressions normalize numeric patterns.

## 5. Combining Extracted Pages

After cleaning, all page texts are combined into a single continuous string.

A separate list called `starts` stores the starting character position of each page in the combined text.

This is important because we need to map each generated chunk back to its approximate original PDF page.

## 6. Chunking Strategy

We use LangChain's `RecursiveCharacterTextSplitter`.

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_CHARS = 3000
OVERLAP_CHARS = 400

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_CHARS,
    chunk_overlap=OVERLAP_CHARS,
    separators=["\n\n", "\n", ". ", " ", ""],
    add_start_index=True,
)
```

### Chunk Size

The target chunk size is 3,000 characters.

Each section is divided into smaller text segments of approximately this size.

### Chunk Overlap

The overlap is configured to 400 characters.

This means consecutive chunks retain some common text.

The purpose is to preserve contextual information when a sentence or concept crosses a chunk boundary.

The approximate overlap percentage is:

\[
\frac{400}{3000} \times 100 = 13.33\%
\]

### Recursive Splitting

The splitter attempts to divide text using the following separator hierarchy:

1. `\n\n` – Paragraph boundaries.
2. `\n` – Line boundaries.
3. `. ` – Sentence boundaries.
4. ` ` – Word boundaries.
5. `""` – Individual characters.

It prefers meaningful text boundaries over arbitrary character-based splitting.

If a large paragraph cannot fit within the target size, the splitter tries smaller separators.

**Important:** Chunk size is measured in characters, not tokens. Actual chunk lengths may vary depending on the text and separator boundaries.

## 7. Page Number Mapping

To maintain source traceability, each chunk is associated with its approximate original PDF page.

The splitter is configured with:

```python
add_start_index=True
```

This stores the chunk's starting character position within the section text.

The original document offset is calculated as:

```python
offset = section_start + chunk_start_index
```

The `bisect_right()` function is then used with the page starting positions to identify the corresponding PDF page.

This allows us to associate retrieved chunks with their source pages.

## 8. Metadata Generation

Each chunk is stored with metadata.

Example:

```json
{
    "id": "NVDA_FY2026_1A_0001",
    "ticker": "NVDA",
    "fiscal_year": 2026,
    "section": "Item 1A",
    "section_name": "Risk Factors",
    "page": 12,
    "source_file": "NVDA_FY2026_10K.pdf",
    "text": "NVIDIA faces various business risks..."
}
```

Metadata fields:

| Field | Description |
|---|---|
| id | Unique chunk identifier |
| ticker | Company ticker |
| fiscal_year | Financial year of the report |
| section | Annual report section |
| section_name | Human-readable section name |
| page | Approximate original PDF page |
| source_file | Original PDF filename |
| text | Extracted chunk content |

Metadata is essential for filtering retrieval results and generating source citations.

## 9. Output Format – JSONL

All generated chunks are stored in:

```text
data/chunks.jsonl
```

JSONL (JSON Lines) stores one independent JSON object per line.

Example:

```json
{"id":"NVDA_FY2026_1A_0001","ticker":"NVDA","section":"Item 1A","page":12,"text":"First chunk..."}
{"id":"NVDA_FY2026_1A_0002","ticker":"NVDA","section":"Item 1A","page":13,"text":"Second chunk..."}
```

This format makes it convenient to process chunks individually during embedding generation and vector database ingestion.

## 10. Overall Processing Pipeline

```text
SEC 10-K PDF
     |
     v
PDF Text Extraction (pypdf)
     |
     v
Text Cleaning
     |
     v
Combine Page Text
     |
     v
Section Detection (Regex)
     |
     v
Extract Target Sections
     |
     v
Recursive Character Text Splitter
     |
     v
Generate Chunks with Overlap
     |
     v
Attach Metadata and Page Information
     |
     v
Save to chunks.jsonl
     |
     v
Embedding Generation (Next Stage)
     |
     v
Chroma Vector Database (Next Stage)
```

## 11. Why This Approach?

This approach uses section-aware chunking instead of blindly splitting the complete annual report.

Benefits:

- Focuses on financially relevant narrative sections.
- Preserves some context between chunks.
- Retains company and fiscal-year metadata.
- Supports source-page attribution.
- Creates a consistent input format for embedding generation and vector search.

## 12. Current Scope and Limitations

- Only four target sections are selected in the current implementation.
- Section detection relies on regular expressions and may require validation across different company filing formats.
- Header and footer removal uses a heuristic and may remove some legitimate repeated text.
- Chunk sizes are character-based rather than token-based.
- Page numbers are approximate and should be validated against the original PDF.
- Scanned PDFs may require OCR if they do not contain extractable text.

## 13. Next Step

The generated chunks will be passed to an embedding model.

The embedding model converts each chunk into a numerical vector representing its semantic meaning.

These vectors, along with the original text and metadata, will be stored in Chroma for semantic retrieval.

The Document Analyst Agent will later use this vector database to retrieve relevant information in response to user questions.