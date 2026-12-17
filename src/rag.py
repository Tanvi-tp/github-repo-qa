"""Core RAG pipeline: download a public GitHub repo, index it, answer questions with citations."""
import hashlib
import os
import re
import shutil
import stat
import subprocess
import tempfile
import threading
from collections import Counter, OrderedDict
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
llm = Groq(api_key=os.getenv("GROQ_API_KEY"))
embedder = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.EphemeralClient()

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", "vendor", ".next", "target"}
EXTS = {".py", ".md", ".txt", ".js", ".ts", ".tsx", ".jsx", ".java", ".go", ".rs",
        ".c", ".cpp", ".h", ".cs", ".rb", ".php", ".sh", ".yml", ".yaml", ".toml"}
MAX_FILES = 300
MAX_FILE_BYTES = 150_000
MAX_TOTAL_CHARS = 1_000_000
MAX_CACHED_REPOS = 8
CHUNK_CHARS = 500
OVERLAP_LINES = 3

GITHUB_RE = re.compile(r"^https://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?/?$")

_cache = OrderedDict()
_cache_lock = threading.Lock()
_index_lock = threading.Lock()


def parse_github_url(url):
    m = GITHUB_RE.match((url or "").strip())
    if not m:
        raise ValueError("Please paste a link like https://github.com/owner/repo")
    return m.group(1), m.group(2)


def _force_remove(func, path, exc_info):
    os.chmod(path, stat.S_IWRITE)
    func(path)


def clone_repo(owner, name, dest):
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", f"https://github.com/{owner}/{name}.git", str(dest)],
            check=True, capture_output=True, text=True, timeout=120,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        )
    except Exception:
        raise ValueError("Could not download that repository. Check that it exists and is public.")


def load_documents(repo_dir):
    docs, total, truncated = [], 0, False
    for path in sorted(repo_dir.rglob("*")):
        rel = path.relative_to(repo_dir)
        if not path.is_file() or path.suffix.lower() not in EXTS:
            continue
        if any(p in SKIP_DIRS for p in rel.parts) or path.stat().st_size > MAX_FILE_BYTES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if not text.strip():
            continue
        if len(docs) >= MAX_FILES or total + len(text) > MAX_TOTAL_CHARS:
            truncated = True
            break
        docs.append({"path": rel.as_posix(), "text": text})
        total += len(text)
    return docs, truncated


def chunk_file(doc, max_chars=CHUNK_CHARS, overlap_lines=OVERLAP_LINES):
    lines = doc["text"].splitlines()
    chunks = []
    start = 0
    while start < len(lines):
        end = start
        size = 0
        while end < len(lines) and (size + len(lines[end]) + 1 <= max_chars or end == start):
            size += len(lines[end]) + 1
            end += 1
        text = "\n".join(lines[start:end])
        if text.strip():
            chunks.append({"path": doc["path"], "start_line": start + 1, "end_line": end, "text": text})
        if end >= len(lines):
            break
        start = max(end - overlap_lines, start + 1)
    return chunks


def get_index(key):
    with _cache_lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    return None


def index_repo(url):
    owner, name = parse_github_url(url)
    key = f"{owner}/{name}".lower()

    cached = get_index(key)
    if cached:
        return cached

    with _index_lock:
        cached = get_index(key)
        if cached:
            return cached

        tmp = Path(tempfile.mkdtemp(prefix="repoqa_"))
        try:
            clone_repo(owner, name, tmp / "repo")
            docs, truncated = load_documents(tmp / "repo")
        finally:
            shutil.rmtree(tmp, onerror=_force_remove)
        if not docs:
            raise ValueError("No readable code or text files were found in this repository.")

        chunks = [c for d in docs for c in chunk_file(d)]
        texts = [f"File: {c['path']}\n{c['text']}" for c in chunks]
        embs = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)

        col_name = "r_" + hashlib.md5(key.encode()).hexdigest()[:16]
        try:
            client.delete_collection(col_name)
        except Exception:
            pass
        col = client.create_collection(col_name)
        for i in range(0, len(chunks), 500):
            part = slice(i, i + 500)
            col.add(
                ids=[f"c{j}" for j in range(i, min(i + 500, len(chunks)))],
                documents=[c["text"] for c in chunks[part]],
                embeddings=embs[part].tolist(),
                metadatas=[{"path": c["path"], "start_line": c["start_line"], "end_line": c["end_line"]}
                           for c in chunks[part]],
            )

        index = {
            "name": f"{owner}/{name}", "key": key, "collection": col, "collection_name": col_name,
            "files": len(docs), "chunks": len(chunks), "truncated": truncated,
            "chunk_counts": Counter(c["path"] for c in chunks),
            "sizes": {d["path"]: len(d["text"]) for d in docs},
        }
        with _cache_lock:
            _cache[key] = index
            while len(_cache) > MAX_CACHED_REPOS:
                _, old = _cache.popitem(last=False)
                try:
                    client.delete_collection(old["collection_name"])
                except Exception:
                    pass
        return index


def ask(question, index, k=5):
    k = max(1, min(int(k), index["chunks"]))
    q = embedder.encode([question], normalize_embeddings=True).tolist()
    res = index["collection"].query(query_embeddings=q, n_results=k)
    hits = [{"text": d, **m} for d, m in zip(res["documents"][0], res["metadatas"][0])]
    context = "\n\n".join(f"[{h['path']}:{h['start_line']}-{h['end_line']}]\n{h['text']}" for h in hits)
    prompt = f"""You answer questions about the GitHub repository {index['name']}.
Rules:
1. Use ONLY the context below. Do not use outside knowledge about this project, even if you recognise it.
2. Mention only files, classes and functions whose names appear in the context.
3. Cite the file and line range after each claim, like [model.py:10-40].
4. If the answer is not in the context, reply exactly: "I can't find that in the retrieved files."

Context:
{context}

Question: {question}"""
    resp = llm.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": prompt}], temperature=0)
    sources = sorted({f"{h['path']}:{h['start_line']}-{h['end_line']}" for h in hits})
    return resp.choices[0].message.content, sources