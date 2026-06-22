"""Knowledge graph construction for legal documents.

Graph schema:
- Document nodes: `doc::<doc_id>`
- Entity nodes: `entity::<lower_entity_name>`
- Edges:
  - `contains` (document -> entity)
  - `co_occurs` (entity <-> entity, weighted by shared documents)
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import networkx as nx
from loguru import logger
from tqdm import tqdm

from src.config import GRAPH_DIR, ModelConfig
from src.ingest import Document
from src.ollama_client import chat_with_retry
from src.runtime import strict_runtime_enabled


ENTITY_EXTRACTION_PROMPT = """\
You are a legal-domain information extraction system.

Read the legal document snippet and extract 3 to 6 high-value entities.
Allowed entity types: case, statute, party, doctrine, jurisdiction.

Rules:
- Preserve canonical legal names where possible.
- Keep entities specific (avoid generic words like "court" unless it is a formal name).
- Return strict JSON only.

Document:
\"\"\"
{document}
\"\"\"

Return format:
{{
  \"entities\": [
    {{\"name\": \"...\", \"type\": \"case|statute|party|doctrine|jurisdiction\", \"description\": \"...\"}}
  ]
}}
"""


COMMUNITY_SUMMARY_PROMPT = """\
You are summarizing a legal concept community from a document graph.

Entities in this community:
{entity_list}

Write 3 to 5 sentences that explain:
1) The central legal theme.
2) The statutes/cases/doctrines that anchor the theme.
3) Why these entities are frequently discussed together.

Do not output bullets. Return plain text.
"""


def _safe_json_loads(text: str) -> dict[str, Any]:
    """Parse JSON safely, including fence stripping fallback."""

    cleaned = text.strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        cleaned = cleaned.replace("```json", "").replace("```", "").strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start >= 0 and end > start:
                return json.loads(cleaned[start : end + 1])
            raise


def _extract_entities_for_one_document(doc: Document, model: str, max_retries: int = 3) -> list[dict]:
    """Extract entities from a single document using local Ollama."""

    prompt = ENTITY_EXTRACTION_PROMPT.format(document=doc.text[:2_500])
    last_error: Exception | None = None

    for attempt in range(max_retries):
        try:
            response = chat_with_retry(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                format="json",
                options={"temperature": 0, "num_predict": 500},
                request_label="entity_extraction",
            )
            raw = response["message"]["content"]
            parsed = _safe_json_loads(raw)
            entities = parsed.get("entities", [])

            cleaned_entities: list[dict] = []
            for entity in entities:
                if not isinstance(entity, dict):
                    continue
                name = str(entity.get("name", "")).strip()
                if not name:
                    continue
                cleaned_entities.append(
                    {
                        "name": name,
                        "type": str(entity.get("type", "doctrine")).strip().lower(),
                        "description": str(entity.get("description", "")).strip(),
                    }
                )
            return cleaned_entities
        except Exception as exc:  # pragma: no cover - runtime dependent
            last_error = exc
            wait_seconds = 2 ** attempt
            time.sleep(wait_seconds)

    logger.warning("Entity extraction failed for {}: {!r}", doc.doc_id, last_error)
    if strict_runtime_enabled():
        raise RuntimeError(
            f"Entity extraction failed in strict mode for doc_id={doc.doc_id}: {last_error!r}"
        )
    return []


def extract_entities_for_corpus(
    documents: list[Document],
    cfg: ModelConfig,
    cache_path: Path = GRAPH_DIR / "entities.json",
) -> dict[str, list[dict]]:
    """Extract entities with resumable JSON cache."""

    cache_path.parent.mkdir(parents=True, exist_ok=True)

    cache: dict[str, list[dict]] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text())
            logger.info("Loaded {} cached entity entries", len(cache))
        except json.JSONDecodeError:
            logger.warning("Entity cache was invalid JSON and will be rebuilt")

    pending_docs = [doc for doc in documents if doc.doc_id not in cache]
    if not pending_docs:
        logger.info("Entity cache already complete")
        return cache

    logger.info(
        "Extracting entities for {} docs with model={} workers={}",
        len(pending_docs),
        cfg.entity_extraction_model,
        max(1, min(2, cfg.entity_workers)) if strict_runtime_enabled() else cfg.entity_workers,
    )

    completed = 0
    max_workers = max(1, min(2, cfg.entity_workers)) if strict_runtime_enabled() else cfg.entity_workers
    pool = ThreadPoolExecutor(max_workers=max_workers)
    futures = {
        pool.submit(_extract_entities_for_one_document, doc, cfg.entity_extraction_model): doc
        for doc in pending_docs
    }
    try:
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Entity extraction"):
            doc = futures[fut]
            cache[doc.doc_id] = fut.result()
            completed += 1
            if completed % 10 == 0:
                cache_path.write_text(json.dumps(cache, indent=2))
    except Exception:
        for pending in futures:
            pending.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

    cache_path.write_text(json.dumps(cache, indent=2))
    logger.info("Entity extraction finished for {} docs", len(cache))
    return cache


def build_knowledge_graph(
    documents: list[Document],
    entity_cache: dict[str, list[dict]],
) -> nx.Graph:
    """Build heterogeneous knowledge graph from docs and extracted entities."""

    graph = nx.Graph()

    for doc in documents:
        graph.add_node(
            f"doc::{doc.doc_id}",
            node_type="doc",
            doc_id=doc.doc_id,
            source=doc.source,
            label_names=doc.label_names,
            labels=doc.labels,
        )

    co_occurs: dict[tuple[str, str], int] = {}

    for doc_id, entities in entity_cache.items():
        if not entities:
            continue

        doc_node = f"doc::{doc_id}"
        if doc_node not in graph:
            continue

        entity_nodes: list[str] = []
        for entity in entities:
            raw_name = str(entity.get("name", "")).strip()
            if not raw_name:
                continue
            entity_node = f"entity::{raw_name.lower()}"

            if entity_node not in graph:
                graph.add_node(
                    entity_node,
                    node_type="entity",
                    name=raw_name,
                    entity_type=str(entity.get("type", "doctrine")),
                    description=str(entity.get("description", "")),
                    doc_count=0,
                )

            graph.nodes[entity_node]["doc_count"] += 1
            graph.add_edge(doc_node, entity_node, relation="contains", weight=1)
            entity_nodes.append(entity_node)

        for i, left in enumerate(entity_nodes):
            for right in entity_nodes[i + 1 :]:
                key = (left, right) if left < right else (right, left)
                co_occurs[key] = co_occurs.get(key, 0) + 1

    for (left, right), weight in co_occurs.items():
        graph.add_edge(left, right, relation="co_occurs", weight=weight)

    n_docs = sum(1 for _, data in graph.nodes(data=True) if data.get("node_type") == "doc")
    n_entities = sum(1 for _, data in graph.nodes(data=True) if data.get("node_type") == "entity")

    logger.info(
        "Graph built: doc_nodes={} entity_nodes={} edges={}",
        n_docs,
        n_entities,
        graph.number_of_edges(),
    )
    return graph


def detect_communities(graph: nx.Graph, min_community_size: int = 3) -> list[set[str]]:
    """Detect entity communities using Louvain, with fallback to greedy modularity."""

    entity_nodes = [
        node
        for node, attrs in graph.nodes(data=True)
        if attrs.get("node_type") == "entity"
    ]
    subgraph = graph.subgraph(entity_nodes).copy()

    if subgraph.number_of_nodes() == 0:
        return []

    # Remove isolated entity nodes from community detection.
    subgraph = subgraph.subgraph([node for node in subgraph.nodes if subgraph.degree(node) > 0]).copy()
    if subgraph.number_of_nodes() == 0:
        return []

    try:
        import community as community_louvain

        partition = community_louvain.best_partition(subgraph, weight="weight", random_state=42)
        bucketed: dict[int, set[str]] = {}
        for node, community_id in partition.items():
            bucketed.setdefault(int(community_id), set()).add(node)
        communities = [members for members in bucketed.values() if len(members) >= min_community_size]
    except ImportError:
        raw = nx.community.greedy_modularity_communities(subgraph, weight="weight")
        communities = [set(group) for group in raw if len(group) >= min_community_size]

    communities.sort(key=len, reverse=True)
    logger.info("Detected {} communities", len(communities))
    return communities


def _summarize_single_community(community: set[str], graph: nx.Graph, model: str) -> dict:
    """Summarize one community with an LLM."""

    lines: list[str] = []
    related_doc_ids: set[str] = set()

    for node in sorted(community)[:25]:
        attrs = graph.nodes[node]
        lines.append(
            f"- {attrs.get('name', node)} ({attrs.get('entity_type', 'unknown')}): {attrs.get('description', '')}"
        )
        for neighbor in graph.neighbors(node):
            n_attrs = graph.nodes[neighbor]
            if n_attrs.get("node_type") == "doc":
                related_doc_ids.add(str(n_attrs.get("doc_id")))

    prompt = COMMUNITY_SUMMARY_PROMPT.format(entity_list="\n".join(lines))

    try:
        response = chat_with_retry(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.2, "num_predict": 280},
            request_label="community_summary",
        )
        summary = response["message"]["content"].strip()
    except Exception as exc:  # pragma: no cover
        if strict_runtime_enabled():
            raise RuntimeError(f"Community summary failed in strict mode: {exc!r}") from exc
        logger.warning("Community summary generation failed: {!r}", exc)
        summary = "[PLACEHOLDER] Community summary will be generated during execution."

    return {
        "summary": summary,
        "size": len(community),
        "entity_names": [graph.nodes[node].get("name", node) for node in sorted(community)[:25]],
        "doc_ids": sorted(doc_id for doc_id in related_doc_ids if doc_id),
    }


def summarise_communities(
    graph: nx.Graph,
    communities: list[set[str]],
    cfg: ModelConfig,
    cache_path: Path = GRAPH_DIR / "community_summaries.json",
) -> dict[int, dict]:
    """Generate LLM summaries for communities with resumable cache."""

    cache_path.parent.mkdir(parents=True, exist_ok=True)

    cache: dict[int, dict] = {}
    if cache_path.exists():
        try:
            cache = {int(key): value for key, value in json.loads(cache_path.read_text()).items()}
            logger.info("Loaded {} cached community summaries", len(cache))
        except json.JSONDecodeError:
            logger.warning("Community summary cache was invalid JSON and will be rebuilt")

    pending = [idx for idx in range(len(communities)) if idx not in cache]
    if not pending:
        logger.info("Community summary cache already complete")
        return cache

    max_workers = max(1, min(2, cfg.entity_workers)) if strict_runtime_enabled() else cfg.entity_workers
    pool = ThreadPoolExecutor(max_workers=max_workers)
    futures = {
        pool.submit(_summarize_single_community, communities[idx], graph, cfg.generator_model): idx
        for idx in pending
    }
    try:
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Community summaries"):
            idx = futures[fut]
            cache[idx] = fut.result()
            cache_path.write_text(json.dumps({str(k): v for k, v in cache.items()}, indent=2))
    except Exception:
        for pending_future in futures:
            pending_future.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

    logger.info("Generated {} community summaries", len(cache))
    return cache


def save_graph(
    graph: nx.Graph,
    community_summaries: dict[int, dict] | None,
    out_dir: Path = GRAPH_DIR,
) -> None:
    """Persist graph and optional community summaries."""

    out_dir.mkdir(parents=True, exist_ok=True)

    import pickle

    with (out_dir / "graph.pkl").open("wb") as file:
        pickle.dump(graph, file, protocol=pickle.HIGHEST_PROTOCOL)

    if community_summaries is not None:
        (out_dir / "community_summaries.json").write_text(
            json.dumps({str(k): v for k, v in community_summaries.items()}, indent=2)
        )

    logger.info(
        "Saved graph artifacts to {} (nodes={}, edges={})",
        out_dir,
        graph.number_of_nodes(),
        graph.number_of_edges(),
    )


def load_graph(out_dir: Path = GRAPH_DIR) -> tuple[nx.Graph, dict[int, dict]]:
    """Load graph + community summaries from disk."""

    import pickle

    graph_path = out_dir / "graph.pkl"
    if not graph_path.exists():
        raise FileNotFoundError(f"Graph artifact not found: {graph_path}")

    with graph_path.open("rb") as file:
        graph = pickle.load(file)

    summaries: dict[int, dict] = {}
    summary_path = out_dir / "community_summaries.json"
    if summary_path.exists():
        summaries = {int(key): value for key, value in json.loads(summary_path.read_text()).items()}

    logger.info(
        "Loaded graph artifacts from {} (nodes={}, edges={}, summaries={})",
        out_dir,
        graph.number_of_nodes(),
        graph.number_of_edges(),
        len(summaries),
    )
    return graph, summaries
