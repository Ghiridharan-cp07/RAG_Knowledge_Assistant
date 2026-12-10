"""Persistent response cache and cache-key generation."""
from __future__ import annotations
import hashlib, json, logging, math, re, sqlite3, threading, time, uuid
from contextlib import closing, contextmanager
from functools import wraps
from pathlib import Path
from . import config, tracing
from .prompt import SYSTEM_PROMPT

log = logging.getLogger(__name__)
# Keep pending recovery alive even after an assistant is closed or collected.
_corpora = {}
_corpora_lock = threading.Lock()


class CorpusState:
    """One publication boundary per local corpus, shared inside this process."""
    def __init__(self, identity=None):
        self.identity = identity or corpus_identity(config.QDRANT_PATH, config.QDRANT_COLLECTION_NAME)
        self.lock = threading.RLock()
        self.generation = uuid.uuid4().hex
        self.recovery = None


def corpus_identity(path, collection):
    return hashlib.sha256(json.dumps([str(Path(path).resolve()).casefold(), collection]).encode()).hexdigest()


def corpus_state(path, collection):
    identity = corpus_identity(path, collection)
    with _corpora_lock:
        state = _corpora.get(identity)
        if state is None:
            state = CorpusState(identity)
            _corpora[identity] = state
        return state


def corpus_fingerprint(points):
    records = sorted(([str(p.id), p.payload, p.vector] for p in points), key=lambda p: p[0])
    return hashlib.sha256(json.dumps(records, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def points_match(expected, actual):
    """Compare compensation snapshots, allowing cosine-store float rounding."""
    def vectors_match(left, right):
        if isinstance(left, dict) and isinstance(right, dict):
            return left.keys() == right.keys() and all(vectors_match(left[k], right[k]) for k in left)
        if isinstance(left, list) and isinstance(right, list):
            return len(left) == len(right) and all(vectors_match(a, b) for a, b in zip(left, right))
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            return math.isclose(left, right, rel_tol=1e-6, abs_tol=1e-7)
        return left == right
    old = {str(p.id): p for p in expected}
    new = {str(p.id): p for p in actual}
    return len(old) == len(expected) and len(new) == len(actual) and old.keys() == new.keys() and all(
        old[k].payload == new[k].payload and vectors_match(old[k].vector, new[k].vector) for k in old)


def _fail_open(operation):
    @wraps(operation)
    def optional(*args, **kwargs):
        try:
            return operation(*args, **kwargs)
        except (sqlite3.Error, OSError, ValueError, TypeError, UnicodeError, OverflowError) as exc:
            # No SQL text, path, query, document content or exception message.
            log.warning('Response cache %s unavailable (%s); bypassing cache.',
                        operation.__name__, type(exc).__name__)
            if operation.__name__ == 'set':
                tracing.cache_write_outcome('failed_open', type(exc).__name__)
            return None
    return optional


@_fail_open
def create_cache(path: Path, ttl: int):
    return ResponseCache(path, ttl)


def _normalise_query(text: str) -> str:
    return re.sub(r'\s+', ' ', text.strip()).casefold()


def valid_payload(answer: str, sources: list[dict]) -> bool:
    """Check the cached representation of the existing RAG citation contract."""
    if not isinstance(answer, str) or not answer.strip() or not isinstance(sources, list):
        return False
    source_ids = set()
    for source in sources:
        if not isinstance(source, dict):
            return False
        ident = source.get('evidence_id')
        if type(ident) is not int or ident < 1 or ident in source_ids:
            return False
        if not any(isinstance(source.get(k), str) and source[k].strip()
                   for k in ('file_name', 'document_id')):
            return False
        for key, minimum in (('page', 1), ('slide', 1), ('row_number', 1), ('chunk_index', 0)):
            if key in source and (type(source[key]) is not int or source[key] < minimum):
                return False
        if 'row_numbers' in source and (not isinstance(source['row_numbers'], list) or
                any(type(n) is not int or n < 1 for n in source['row_numbers'])):
            return False
        for key in ('file_name', 'document_id', 'section_path', 'control_id',
                    'approval_status', 'content_qualification'):
            if key in source and (not isinstance(source[key], str) or not source[key].strip()):
                return False
        source_ids.add(ident)
    tokens = re.findall(r'\[Evidence[^\]]*\]', answer, flags=re.I)
    if any(not re.fullmatch(r'\[Evidence\s+\d+\]', token, flags=re.I) for token in tokens):
        return False
    cited_ids = {int(n) for n in re.findall(r'\[Evidence\s+(\d+)\]', answer, flags=re.I)}
    if cited_ids:
        return cited_ids == source_ids and bool(re.sub(
            r'\[Evidence\s+\d+\]', '', answer, flags=re.I).strip())
    if sources:
        return False
    return answer in {
        'I could not verify the evidence references in the model response.',
        'I could not verify a substantive answer from the model response.',
        'I could not verify a source-attributed answer from the retrieved evidence.',
    } or bool(re.match(
        r'(?i)^(?:i cannot establish a reliable answer from the supplied evidence|'
        r'(?:it )?cannot be determined from the supplied documents)', answer))


class ResponseCache:
    """Persistent exact-match cache with TTL. Source re-ingestion clears it."""
    def __init__(self, path: Path, ttl: int):
        self.path, self.ttl = Path(path), int(ttl)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._database() as db:
            db.execute('''CREATE TABLE IF NOT EXISTS cache (
                cache_key TEXT PRIMARY KEY, answer TEXT NOT NULL, sources TEXT NOT NULL,
                created REAL NOT NULL, expires REAL NOT NULL)''')

    def _connect(self):
        return sqlite3.connect(self.path, timeout=10)

    @contextmanager
    def _database(self):
        with closing(self._connect()) as db:
            with db:
                yield db

    @_fail_open
    def get(self, key: str) -> dict | None:
        now = time.time()
        with self._database() as db:
            row = db.execute('SELECT answer,sources,expires,created FROM cache WHERE cache_key=?', (key,)).fetchone()
            if not row:
                return None
            try:
                if not isinstance(row[2], (int, float)) or not math.isfinite(row[2]) or row[2] <= now:
                    raise ValueError('Invalid or expired cache timestamp')
                sources = json.loads(row[1])
                if not valid_payload(row[0], sources):
                    raise ValueError('Invalid cache payload')
            except (ValueError, TypeError, UnicodeError, OverflowError):
                # Only remove the observed row: a concurrent UPSERT may be fresh.
                db.execute('DELETE FROM cache WHERE cache_key=? AND answer=? AND sources=? '
                           'AND expires=? AND created=?', (key, *row))
                return None
            return {'answer': row[0], 'sources': sources, 'cache_hit': True}

    @_fail_open
    def set(self, key: str, answer: str, sources: list[dict]) -> None:
        if not valid_payload(answer, sources):
            tracing.cache_write_outcome('skipped_invalid_payload')
            return
        now = time.time()
        with self._database() as db:
            db.execute('''INSERT INTO cache VALUES (?,?,?,?,?) ON CONFLICT(cache_key) DO UPDATE SET
                answer=excluded.answer,sources=excluded.sources,created=excluded.created,expires=excluded.expires''',
                (key, answer, json.dumps(sources, ensure_ascii=False), now, now + self.ttl))
        tracing.cache_write_outcome('written')

    @_fail_open
    def clear(self) -> None:
        with self._database() as db:
            db.execute('DELETE FROM cache')


def _cache_key(question: str, *, corpus_generation=None, corpus_id=None) -> str:
    material = json.dumps({
        'cache_format': 2, 'corpus_generation': corpus_generation, 'corpus_id': corpus_id,
        'question': _normalise_query(question), 'prompt_version': config.PROMPT_VERSION,
        'prompt_hash': hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        'index_version': config.INDEX_VERSION, 'collection': config.QDRANT_COLLECTION_NAME,
        'embedding_model': config.EMBEDDING_MODEL_NAME, 'model': config.OLLAMA_MODEL_NAME,
        'temperature': config.LLM_TEMPERATURE, 'num_ctx': config.LLM_NUM_CTX,
        'max_tokens': config.LLM_MAX_TOKENS,
        'top_k': config.RETRIEVAL_TOP_K, 'min_score': config.RETRIEVAL_MIN_SCORE,
        'retrieval_mode': config.RETRIEVAL_MODE,
        'hybrid': [config.HYBRID_CANDIDATES, config.HYBRID_RRF_CONSTANT,
                   config.HYBRID_LEXICAL_WEIGHT, config.HYBRID_MIN_SCORE],
        'refined': [config.REFINED_ADMISSION, config.REFINED_SELECTION],
    }, sort_keys=True)
    return hashlib.sha256(material.encode()).hexdigest()
