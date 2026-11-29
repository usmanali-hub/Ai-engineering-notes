# PDF parsing library comparison

```
python compare.py
pytest
```

A RAG pipeline that reads PDFs has to pick a parsing library, and "a PDF parsing library" is not
one decision - different libraries trade off extraction accuracy, table handling, and speed
differently, and a choice made without measuring any of that can silently drop content the
pipeline never notices is missing. This lab compares two:

- **pypdf** - pure Python, no external binary, widely used for merging/splitting/encrypting PDFs
  as well as reading them.
- **pdfplumber** - built on `pdfminer.six`, aimed specifically at extracting text and tables with
  more layout awareness than a plain text-stream read.

## Fixtures

`make_sample_pdfs.py` generates two small PDFs with `reportlab` rather than using a found file, so
the comparison is reproducible and the "correct" extracted text is known in advance:

- `sample_text.pdf` - a paragraph and a simple ASCII table, representative of a generated report.
- `sample_scanned.pdf` - a blank page with no text layer at all, standing in for the property that
  actually matters about a scanned PDF for this comparison: there is nothing a text extractor can
  find on the page, whatever library it uses.

## Results (this sandbox, one run; re-run `compare.py` for current numbers)

| pdf | library | chars extracted | looks empty | time (ms) |
|---|---|---|---|---|
| sample_text.pdf | pypdf | 297 | False | 4.19 |
| sample_text.pdf | pdfplumber | 254 | False | 7.68 |
| sample_scanned.pdf | pypdf | 0 | True | 0.63 |
| sample_scanned.pdf | pdfplumber | 0 | True | 0.88 |

What this shows:

- **Both libraries correctly extract nothing from the scanned-like PDF**, and neither raises an
  error or silently fabricates text - a RAG ingestion step still has to explicitly check for this
  (an empty or near-empty extraction) and route that document to OCR or flag it as unusable,
  because neither library does that routing for you.
- **pypdf extracted more characters from the same page** in this run. pdfplumber's layout-aware
  extraction can drop or reflow whitespace-heavy constructs (like the ASCII table's columns)
  differently than a plain text-stream reader; neither number is "more correct" in general, but
  the gap between them is exactly the kind of thing a pipeline should notice rather than assume
  away.
- **pdfplumber is slower** here, consistent with doing more layout analysis per page. For a corpus
  of thousands of pages, that difference compounds and is worth measuring against the actual
  documents a pipeline will ingest, not a two-page sample like this one.
- Neither result says anything about table-structure extraction (pdfplumber's actual strength) -
  this sample's "table" is plain text, not a ruled PDF table - so this comparison is a starting
  point for picking a library on cost and failure mode, not a substitute for testing against the
  pipeline's own real documents.

## What ties this to the RAG project

`rag-knowledge-assistant`'s own corpus loading (`loaders.py`) only reads `.md`/`.txt` today - a
deliberate choice, since its corpus is hand-written notes, not scanned or generated PDFs. This lab
is the groundwork for the day that changes: picking a library honestly, with its failure mode on a
PDF with no text layer tested up front, rather than discovering it only when a real scanned
document silently contributes zero chunks to the index.
