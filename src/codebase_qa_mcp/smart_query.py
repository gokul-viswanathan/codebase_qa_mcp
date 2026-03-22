"""Smart tiered query with background indexing.

Provides immediate query results via grep/git-diff fallbacks while
ChromaDB indexes in the background for future semantic queries.
"""

import hashlib
import logging
import re
import shutil
import subprocess
import threading
from pathlib import Path

from . import config
from .indexer import (
    EXTENSION_TO_LANGUAGE,
    _get_collection_name,
    _get_head_sha,
    _read_state,
    chunk_file,
    index_repository,
    update_index,
)
from .retriever import query_codebase as chromadb_query

logger = logging.getLogger(__name__)

# Track background indexing threads per repo to avoid duplicates
_background_threads: dict[str, threading.Thread] = {}
_bg_lock = threading.Lock()

# Common stop words to filter out of queries
_STOP_WORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "must",
    "i", "me", "my", "we", "our", "you", "your", "he", "she", "it",
    "they", "them", "this", "that", "these", "those",
    "what", "which", "who", "whom", "where", "when", "why", "how",
    "not", "no", "nor", "but", "and", "or", "so", "if", "then",
    "of", "in", "on", "at", "to", "for", "with", "by", "from",
    "up", "about", "into", "through", "during", "before", "after",
    "above", "below", "between", "out", "off", "over", "under",
    "again", "further", "once", "here", "there", "all", "each",
    "every", "both", "few", "more", "most", "other", "some", "such",
    "only", "own", "same", "than", "too", "very", "just",
    "work", "works", "working", "use", "uses", "used", "using",
    "does", "done", "doing", "make", "made", "find", "get",
    "implement", "implemented", "implementation",
})


def smart_query(
    repo_path: str,
    question: str,
    top_k: int = config.TOP_K,
    file_filter: str | None = None,
) -> list[dict]:
    """Main orchestrator: check index freshness and route accordingly.

    - Fresh index + no uncommitted changes → pure ChromaDB (fastest)
    - Fresh index + uncommitted changes → ChromaDB + diff tier
    - Stale/missing index → smart tiered path + background indexing
    """
    repo_path = str(Path(repo_path).resolve())
    collection_name = _get_collection_name(repo_path)
    state = _read_state(collection_name)
    head_sha = _get_head_sha(repo_path)

    index_exists = bool(state and state.get("last_commit_sha"))
    index_fresh = index_exists and state.get("last_commit_sha") == head_sha

    has_uncommitted = _has_uncommitted_changes(repo_path)

    if index_fresh and not has_uncommitted:
        # Fast path: pure ChromaDB semantic search
        results = chromadb_query(repo_path, question, top_k, file_filter)
        return _attach_meta(results, "chromadb")

    if index_fresh and has_uncommitted:
        # Fresh index but uncommitted changes: ChromaDB + diff
        keywords = extract_keywords(question)
        chromadb_results = chromadb_query(repo_path, question, top_k, file_filter)
        diff_results = git_diff_search(repo_path, keywords, config.MAX_DIFF_RESULTS, file_filter)
        merged = merge_and_rank(diff_results, [], chromadb_results, top_k)
        return _attach_meta(merged, "chromadb+diff")

    # Stale or missing index → smart tiered path
    keywords = extract_keywords(question)

    diff_results = git_diff_search(repo_path, keywords, config.MAX_DIFF_RESULTS, file_filter)
    grep_results = grep_search(repo_path, keywords, config.MAX_GREP_RESULTS, file_filter)

    # Tier 3: stale ChromaDB (if exists)
    chromadb_results = []
    if index_exists:
        try:
            chromadb_results = chromadb_query(repo_path, question, top_k, file_filter)
        except Exception:
            logger.debug("Stale ChromaDB query failed, skipping tier 3")

    merged = merge_and_rank(diff_results, grep_results, chromadb_results, top_k)

    # Kick off background indexing
    schedule_background_index(repo_path)

    strategy = "smart"
    tiers_used = []
    if diff_results:
        tiers_used.append("diff")
    if grep_results:
        tiers_used.append("grep")
    if chromadb_results:
        tiers_used.append("stale_chromadb")
    if tiers_used:
        strategy = "smart:" + "+".join(tiers_used)

    return _attach_meta(merged, strategy)


def _attach_meta(results: list[dict], strategy: str) -> list[dict]:
    """Attach _query_meta to the first result (or create a metadata-only entry)."""
    if not results:
        return [{"_query_meta": {"strategy": strategy, "results": 0}}]
    results[0]["_query_meta"] = {"strategy": strategy, "results": len(results)}
    return results


def _has_uncommitted_changes(repo_path: str) -> bool:
    """Check if there are uncommitted changes (staged or unstaged)."""
    try:
        result = subprocess.run(
            ["git", "diff", "--name-only", "HEAD"],
            cwd=repo_path, capture_output=True, text=True, timeout=5,
        )
        staged = subprocess.run(
            ["git", "diff", "--name-only", "--cached"],
            cwd=repo_path, capture_output=True, text=True, timeout=5,
        )
        return bool(result.stdout.strip() or staged.stdout.strip())
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
        return False


# ---------------------------------------------------------------------------
# Keyword extraction
# ---------------------------------------------------------------------------

def extract_keywords(question: str) -> list[str]:
    """Extract grep-effective search terms from a natural language question.

    1. Pull out quoted strings and file paths verbatim
    2. Extract identifiers (camelCase/snake_case)
    3. Generate code variants (camelCase ↔ snake_case)
    4. Extract domain terms after stop-word removal
    5. Deduplicate, sort by specificity (longer first), cap at 15
    """
    keywords: list[str] = []

    # 1. Quoted strings verbatim
    quoted = re.findall(r'"([^"]+)"|\'([^\']+)\'', question)
    for groups in quoted:
        for g in groups:
            if g:
                keywords.append(g)

    # 2. File paths (anything with / or . that looks like a path)
    paths = re.findall(r'[\w./\\-]+\.[\w]+', question)
    for p in paths:
        if '/' in p or '\\' in p or p.count('.') == 1:
            keywords.append(p)

    # 3. Extract identifiers: camelCase, snake_case, PascalCase
    identifiers = re.findall(r'[a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)*', question)
    for ident in identifiers:
        if ident.lower() in _STOP_WORDS:
            continue
        if len(ident) < 3:
            continue
        keywords.append(ident)
        # Generate variants
        for variant in _code_variants(ident):
            if variant != ident and variant.lower() not in _STOP_WORDS and len(variant) >= 3:
                keywords.append(variant)

    # Deduplicate preserving order, sort by length (longer = more specific)
    seen: set[str] = set()
    unique: list[str] = []
    for kw in keywords:
        lower = kw.lower()
        if lower not in seen:
            seen.add(lower)
            unique.append(kw)

    unique.sort(key=len, reverse=True)
    return unique[:15]


def _code_variants(identifier: str) -> list[str]:
    """Generate code naming variants for an identifier.

    camelCase → snake_case, snake_case → camelCase, etc.
    """
    variants = []

    # camelCase/PascalCase → snake_case
    snake = re.sub(r'(?<=[a-z0-9])(?=[A-Z])', '_', identifier).lower()
    if snake != identifier.lower():
        variants.append(snake)

    # snake_case → camelCase
    if '_' in identifier:
        parts = identifier.lower().split('_')
        camel = parts[0] + ''.join(p.capitalize() for p in parts[1:] if p)
        variants.append(camel)
        # Also PascalCase
        pascal = ''.join(p.capitalize() for p in parts if p)
        variants.append(pascal)

    # Strip common prefixes/suffixes for a base term
    for prefix in ('get_', 'set_', 'is_', 'has_', 'get', 'set', 'is', 'has'):
        if identifier.lower().startswith(prefix) and len(identifier) > len(prefix) + 2:
            base = identifier[len(prefix):]
            if base[0] == '_':
                base = base[1:]
            if len(base) >= 3:
                variants.append(base)
            break

    return variants


# ---------------------------------------------------------------------------
# Tier 1: Git diff search
# ---------------------------------------------------------------------------

def git_diff_search(
    repo_path: str,
    keywords: list[str],
    max_results: int = config.MAX_DIFF_RESULTS,
    file_filter: str | None = None,
) -> list[dict]:
    """Search recently changed files for keyword matches.

    Gathers files from:
    - git diff (staged + unstaged)
    - git log -5 (last 5 commits)
    """
    changed_files: set[str] = set()

    # Uncommitted changes (unstaged + staged)
    for cmd in (
        ["git", "diff", "--name-only", "HEAD"],
        ["git", "diff", "--name-only", "--cached"],
    ):
        try:
            result = subprocess.run(
                cmd, cwd=repo_path, capture_output=True, text=True, timeout=5,
            )
            for line in result.stdout.strip().splitlines():
                if line.strip():
                    changed_files.add(line.strip())
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
            pass

    # Last 5 commits
    try:
        result = subprocess.run(
            ["git", "log", "-5", "--name-only", "--pretty=format:"],
            cwd=repo_path, capture_output=True, text=True, timeout=5,
        )
        for line in result.stdout.strip().splitlines():
            if line.strip():
                changed_files.add(line.strip())
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
        pass

    if not changed_files:
        return []

    repo = Path(repo_path).resolve()
    results: list[dict] = []
    keywords_lower = [kw.lower() for kw in keywords]

    for filepath in changed_files:
        if file_filter and file_filter.lower() not in filepath.lower():
            continue

        full_path = repo / filepath
        if not full_path.exists():
            continue

        ext = full_path.suffix.lower()
        if ext not in config.SUPPORTED_EXTENSIONS:
            continue

        try:
            content = full_path.read_text(encoding="utf-8", errors="ignore")
        except (OSError, PermissionError):
            continue

        if not content.strip():
            continue

        file_dict = {
            "path": filepath,
            "content": content,
            "language": EXTENSION_TO_LANGUAGE.get(ext, "text"),
        }
        chunks = chunk_file(file_dict)

        for chunk in chunks:
            chunk_lower = chunk["text"].lower()
            if any(kw in chunk_lower for kw in keywords_lower):
                results.append({
                    "content": chunk["text"],
                    "file_path": chunk["metadata"]["file_path"],
                    "chunk_index": chunk["metadata"]["chunk_index"],
                    "language": chunk["metadata"]["language"],
                    "source": "diff",
                })

        if len(results) >= max_results:
            break

    return results[:max_results]


# ---------------------------------------------------------------------------
# Tier 2: Grep search
# ---------------------------------------------------------------------------

def grep_search(
    repo_path: str,
    keywords: list[str],
    max_results: int = config.MAX_GREP_RESULTS,
    file_filter: str | None = None,
) -> list[dict]:
    """Run ripgrep (or grep fallback) for keyword matches, building context windows."""
    if not keywords:
        return []

    # Use top 5 keywords for the grep pattern
    pattern_keywords = keywords[:5]
    pattern = "|".join(re.escape(kw) for kw in pattern_keywords)

    # Build ignore globs for rg/grep
    rg_available = shutil.which("rg") is not None

    try:
        if rg_available:
            cmd = [
                "rg", "-i", "-n",
                "--context", "5",
                "--max-count", "50",
                "--no-heading",
                "--with-filename",
            ]
            for d in config.IGNORED_DIRS:
                cmd.extend(["--glob", f"!{d}"])
            if file_filter:
                cmd.extend(["--glob", f"*{file_filter}*"])
            cmd.extend([pattern, repo_path])
        else:
            cmd = [
                "grep", "-rni",
                "-B", "5", "-A", "5",
                "--include=*.py", "--include=*.js", "--include=*.ts",
                "--include=*.go", "--include=*.rs", "--include=*.java",
                "--include=*.c", "--include=*.cpp", "--include=*.h",
                pattern, repo_path,
            ]

        result = subprocess.run(
            cmd,
            capture_output=True, text=True,
            timeout=config.GREP_TIMEOUT_SECONDS,
        )
        output = result.stdout
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return []

    if not output:
        return []

    return _parse_grep_output(output, repo_path, max_results, file_filter)


def _parse_grep_output(
    output: str,
    repo_path: str,
    max_results: int,
    file_filter: str | None,
) -> list[dict]:
    """Parse ripgrep/grep output into result chunks.

    Groups consecutive lines by file and builds context windows.
    """
    repo = Path(repo_path).resolve()
    # Collect lines grouped by file
    file_lines: dict[str, list[str]] = {}

    for line in output.splitlines():
        # rg format: filepath:linenum:content  or  filepath-linenum-content (context)
        match = re.match(r'^(.+?)[:-](\d+)[:-](.*)', line)
        if not match:
            continue
        filepath_str, _, content = match.group(1), match.group(2), match.group(3)

        # Normalize to relative path
        try:
            filepath = str(Path(filepath_str).resolve().relative_to(repo))
        except (ValueError, OSError):
            filepath = filepath_str

        if file_filter and file_filter.lower() not in filepath.lower():
            continue

        if filepath not in file_lines:
            file_lines[filepath] = []
        file_lines[filepath].append(content)

    results: list[dict] = []
    for filepath, lines in file_lines.items():
        ext = Path(filepath).suffix.lower()
        language = EXTENSION_TO_LANGUAGE.get(ext, "text")

        # Group lines into context windows (chunks)
        chunk_text = "\n".join(lines[:30])  # Cap per-file context
        if chunk_text.strip():
            results.append({
                "content": chunk_text,
                "file_path": filepath,
                "chunk_index": 0,
                "language": language,
                "source": "grep",
            })

        if len(results) >= max_results:
            break

    return results[:max_results]


# ---------------------------------------------------------------------------
# Merge and rank
# ---------------------------------------------------------------------------

def merge_and_rank(
    diff_results: list[dict],
    grep_results: list[dict],
    chromadb_results: list[dict],
    top_k: int,
) -> list[dict]:
    """Deduplicate and rank results across tiers.

    Scoring: diff=3, grep=2, chromadb=1 + semantic similarity bonus.
    """
    seen_fingerprints: set[str] = set()
    scored: list[tuple[float, dict]] = []

    def fingerprint(item: dict) -> str:
        content = item.get("content", "")
        text = content[:200].strip()
        return hashlib.md5(text.encode()).hexdigest()

    def add_items(items: list[dict], base_score: float) -> None:
        for item in items:
            fp = fingerprint(item)
            if fp in seen_fingerprints:
                continue
            seen_fingerprints.add(fp)

            score = base_score
            # ChromaDB results have a distance (lower = better)
            if "distance" in item and item["distance"] is not None:
                # Convert distance to a bonus (0-1 range, lower distance = higher bonus)
                score += max(0, 1.0 - item["distance"])

            scored.append((score, item))

    add_items(diff_results, 3.0)
    add_items(grep_results, 2.0)
    add_items(chromadb_results, 1.0)

    # Sort by score descending
    scored.sort(key=lambda x: x[0], reverse=True)

    return [item for _, item in scored[:top_k]]


# ---------------------------------------------------------------------------
# Background indexing
# ---------------------------------------------------------------------------

def schedule_background_index(repo_path: str) -> None:
    """Spawn a daemon thread to index/update the repo in the background.

    Prevents duplicate threads for the same repo.
    """
    repo_path = str(Path(repo_path).resolve())

    with _bg_lock:
        existing = _background_threads.get(repo_path)
        if existing is not None and existing.is_alive():
            return  # Already indexing

        thread = threading.Thread(
            target=_background_index_worker,
            args=(repo_path,),
            daemon=True,
            name=f"bg-index-{Path(repo_path).name}",
        )
        _background_threads[repo_path] = thread
        thread.start()
        logger.info("Background indexing started for %s", repo_path)


def _background_index_worker(repo_path: str) -> None:
    """Worker that runs in a daemon thread to index a repo."""
    try:
        collection_name = _get_collection_name(repo_path)
        state = _read_state(collection_name)

        if state and state.get("last_commit_sha"):
            logger.info("Background incremental update for %s", repo_path)
            update_index(repo_path)
        else:
            logger.info("Background full index for %s", repo_path)
            index_repository(repo_path)

        logger.info("Background indexing completed for %s", repo_path)
    except Exception:
        logger.exception("Background indexing failed for %s", repo_path)
    finally:
        with _bg_lock:
            _background_threads.pop(repo_path, None)
