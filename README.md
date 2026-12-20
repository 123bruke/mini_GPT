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
