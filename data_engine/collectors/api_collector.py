"""Adapters for JSON, MediaWiki, feeds, GraphQL, and Common Crawl APIs."""

from __future__ import annotations

import json
import os
from typing import Any, Iterator
from urllib.parse import parse_qsl, quote, urlencode, urljoin, urlparse, urlunparse

from ..readers.base_reader import parse_payload
from ..readers.parsers.json_reader import records_from_json
from .web_crawler import HttpClient


def add_query_params(url: str, params: dict[str, str]) -> str:
    parsed = urlparse(url)
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    query.update(params)
    return urlunparse(parsed._replace(query=urlencode(query)))


def _auth(spec: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    headers: dict[str, str] = {}
    params: dict[str, str] = {}
    env_name = spec.get("api_key_env")
    if not env_name:
        return headers, params
    key = os.environ.get(str(env_name))
    if not key:
        raise ValueError(f"Set the {env_name} environment variable to use this source.")
    if spec.get("api_key_parameter"):
        params[str(spec["api_key_parameter"])] = key
    else:
        header = str(spec.get("api_key_header", "Authorization"))
        headers[header] = f"Bearer {key}" if header.lower() == "authorization" else key
    return headers, params


def collect_api_records(
    spec: dict[str, Any],
    client: HttpClient,
    params: dict[str, str] | None = None,
    pages: int = 1,
    graphql_query: str | None = None,
) -> Iterator[dict[str, Any]]:
    kind = str(spec["kind"])
    url = str(spec["url"])
    headers, auth_params = _auth(spec)
    query_params = {**spec.get("params", {}), **(params or {}), **auth_params}

    if kind == "mediawiki":
        query = {
            "action": "query",
            "generator": "allpages",
            "gaplimit": "max",
            "prop": "extracts",
            "explaintext": "1",
            "format": "json",
            "formatversion": "2",
            **query_params,
        }
        for _ in range(pages):
            body, _, final_url = client.get(add_query_params(url, query), headers)
            response = json.loads(body)
            for page in response.get("query", {}).get("pages", []):
                if isinstance(page, dict) and page.get("extract"):
                    title = quote(str(page.get("title", "")).replace(" ", "_"))
                    host = urlparse(final_url).hostname
                    yield {
                        **page,
                        "text": page["extract"],
                        "url": f"https://{host}/wiki/{title}",
                    }
            continuation = response.get("continue")
            if not isinstance(continuation, dict):
                return
            query.update({str(key): str(value) for key, value in continuation.items()})
        return

    if kind == "commoncrawl":
        index_name = query_params.pop("index", None)
        if index_name:
            index_url = urljoin(url.rstrip("/") + "/", f"{index_name}-index")
        elif urlparse(url).path.rstrip("/").endswith("-index"):
            index_url = url
        else:
            raise ValueError("Common Crawl needs --param index=CC-MAIN-... or a direct index URL.")
        if not query_params.get("url"):
            raise ValueError("Common Crawl needs --param url=example.org/* to search its index.")
        body, _, _ = client.get(add_query_params(index_url, {**query_params, "output": "json"}), headers)
        matches = 0
        for line in body.decode("utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            match = json.loads(line)
            filename = match.get("filename")
            offset = int(match.get("offset", -1))
            length = int(match.get("length", 0))
            if not isinstance(filename, str) or offset < 0 or length <= 0:
                continue
            archive_url = urljoin("https://data.commoncrawl.org/", filename.lstrip("/"))
            archive, content_type, final_url = client.get(
                archive_url,
                {"Range": f"bytes={offset}-{offset + length - 1}"},
            )
            yield from parse_payload(archive, content_type or "application/warc+gzip", final_url)
            matches += 1
            if matches >= pages:
                return
        return

    if kind == "graphql":
        if not graphql_query:
            raise ValueError("GraphQL sources require --graphql-query.")
        body = json.dumps({"query": graphql_query, "variables": query_params}).encode("utf-8")
        response, _, _ = client.request(
            "POST",
            url,
            {"Content-Type": "application/json", **headers},
            body,
        )
        yield from records_from_json(json.loads(response.decode("utf-8")))
        return

    if kind in {"rss", "atom", "file"}:
        payload, content_type, final_url = client.get(url, headers)
        yield from parse_payload(payload, content_type, final_url)
        return

    if kind != "json":
        raise ValueError(f"Unsupported API source kind: {kind}")

    page_param = spec.get("page_parameter")
    start_page = int(spec.get("start_page", 1))
    page_step = int(spec.get("page_step", 1))
    next_url: str | None = None
    for page in range(start_page, start_page + pages):
        query = dict(query_params)
        if page_param:
            query[str(page_param)] = str(start_page + (page - start_page) * page_step)
        page_url = next_url or add_query_params(url, query)
        payload, content_type, final_url = client.get(page_url, headers)
        response = json.loads(payload.decode("utf-8"))
        records = list(records_from_json(response))
        if not records:
            records = list(parse_payload(payload, content_type or "application/json", final_url))
        yield from records
        next_value = response.get("next") if isinstance(response, dict) else None
        next_url = next_value if isinstance(next_value, str) and next_value else None
        if not page_param and not next_url:
            return
