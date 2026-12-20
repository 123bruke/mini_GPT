# GPT data collection

`download_dataset.py` collects text into `data/processed/train.jsonl`. Every
line has a normalized `text` field plus source, license, collection-time, and
record metadata. A neighboring SQLite file keeps the deduplication index, so
re-running a collection adds new records without duplicating existing text.

Run commands from this directory:

```powershell
python -m pip install -r requirements.txt
python download_dataset.py
python download_dataset.py --list-sources
python download_dataset.py --source fineweb --limit 1000
python download_dataset.py --source wikipedia --pages 10 --limit 500
python download_dataset.py --source bbc-news --output data/processed/news.jsonl
```

The default is a 5,000-record streaming sample from TinyStories. Hugging Face
datasets use their `train` split by default; change it with `--split`.
Training code can consume the corpus incrementally without loading it all into
memory:

```python
from pathlib import Path
from download_dataset import load_texts

for text in load_texts(Path("data/processed/train.jsonl")):
    # Pass text to your tokenizer or training batch builder.
    ...
```

## Shared data-reading pipeline

`data_reader.py` is the common reader used by the collector and can also read
local files. It detects the format, extracts text and available metadata,
normalizes each item, then validates it. For example:

```powershell
python download_dataset.py --input-file data\raw\articles.csv --license CC-BY-4.0
python download_dataset.py --input-file data\raw\page.html
```

| Component | Responsibility |
| --- | --- |
| `FileReader` | Streams local TXT, JSONL, CSV, and Parquet files; reads other supported files. |
| `FormatDetector` | Detects format from file extension, MIME type, and content signatures. |
| `HtmlParser` | Extracts visible page text, title, author, publication date, license hints, and links. |
| `parse_payload` | Reads HTML, PDF, DOCX, JSON/JSONL, XML/RSS/Atom, CSV, Parquet, and WARC/WET. |
| `DatasetReader` | Streams Hugging Face dataset examples. |
| `TextExtractor` | Produces the actual normalized text, including HTML stored in API fields. |
| `MetadataExtractor` | Preserves title, author, date, and license when supplied by the source. |
| `SchemaNormalizer` | Converts source records into one consistent document structure. |
| `DocumentValidator` | Rejects blank text, missing source fields, and values with incorrect types. |

The local reader streams TXT lines, JSONL entries, CSV rows, and Parquet
batches. It also reads JSON, XML/RSS/Atom, HTML, PDF, DOCX, and WARC/WET. PDF
and Parquet need the optional packages listed below. Hugging Face datasets
are streamed through the same normalization and validation steps.

Each normalized JSONL document has `text`, `title`, `author`, `date`,
`license`, `source` (`id`, `name`, `url`, `collected_at`, and `license`), and
`metadata`. Missing author/date/title values are `null`; unknown license values
remain `"unknown"`. Invalid or empty documents raise an error instead of
silently entering the training corpus.

Python callers can use the same normalized format directly:

```python
from pathlib import Path
from data_reader import DataReader

for document in DataReader.read_file(Path("data/raw/articles.csv")):
    print(document["title"], document["text"])
```

## Other public APIs and files

Built-in HTTP sources support pagination, retries, per-host delays, and
incremental saving. API-specific search terms can be passed as repeated
`--param KEY=VALUE` options. For example:

```powershell
python download_dataset.py --source semantic-scholar --param query=transformers --pages 2
python download_dataset.py --source guardian --param q=climate --pages 2
python download_dataset.py --source common-crawl --param index=CC-MAIN-2025-30 --param url=example.org/* --pages 2
```

Set `GUARDIAN_API_KEY` before using the Guardian API. For a source not in the
built-in list, provide its public endpoint and protocol:

```powershell
python download_dataset.py --source my-feed --url https://example.org/feed.xml --kind rss
python download_dataset.py --source my-api --url https://example.org/api --kind json --param q=history
python download_dataset.py --source my-graphql --url https://example.org/graphql --kind graphql --graphql-query '{ hello }'
```

To save a custom source for repeated use, create `sources.json` next to the
script:

```json
{
  "my-source": {
    "name": "My public source",
    "kind": "json",
    "url": "https://example.org/api",
    "page_parameter": "page",
    "license": "unknown"
  }
}
```

Supported input formats include HTML, TXT, JSON/JSONL, XML/RSS/Atom, CSV,
PDF, DOCX, Parquet, and compressed WARC/WET. PDF input requires `pypdf`;
Parquet input requires `pyarrow`. Install those only when needed:

```powershell
python -m pip install pypdf
python -m pip install pyarrow
```

HTML crawling and sitemap collection follow `robots.txt`, stay on the original
host, and are bounded by `--pages`. The collector uses a one-second default
request delay and retries temporary server/network errors. Verify each
dataset's terms and licenses before training: unknown license metadata is
recorded as `unknown`, not assumed to be permissive. Respect API keys, service
terms, and content rights.
