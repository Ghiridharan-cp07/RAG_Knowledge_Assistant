"""Optional Langfuse observations; never responsible for RAG execution or storage."""
from __future__ import annotations

import logging
import os
import re
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from pathlib import Path

log = logging.getLogger(__name__)
_lock = threading.Lock()
_initialized = False
_client = None
_settings = {}
_cache_storage = ContextVar('tracing_cache_storage', default=None)
_VARIABLES = (
    'LANGFUSE_PUBLIC_KEY', 'LANGFUSE_SECRET_KEY', 'LANGFUSE_BASE_URL',
    'LANGFUSE_ENABLED', 'LANGFUSE_CAPTURE_CONTENT', 'LANGFUSE_TRACING_ENVIRONMENT',
    'LANGFUSE_TRACING_ENABLED',
)


def read_settings(path=None):
    """Read only tracing settings. Never load RAG/provider variables from .env."""
    from dotenv import dotenv_values
    values = dotenv_values(path or Path(__file__).resolve().parents[1] / '.env',
                           interpolate=False)
    return {key: os.environ.get(key, values.get(key) or '') for key in _VARIABLES}


def _true(value, default=False):
    return str(value or str(default)).strip().lower() == 'true'


def get_client():
    global _initialized, _client, _settings
    if _initialized:
        return _client
    with _lock:
        if _initialized:
            return _client
        try:
            _settings = read_settings()
            if (not _true(_settings['LANGFUSE_ENABLED'], True)
                    or not _true(_settings['LANGFUSE_TRACING_ENABLED'], True)):
                return None
            if not all(_settings[k].strip() for k in
                       ('LANGFUSE_PUBLIC_KEY', 'LANGFUSE_SECRET_KEY', 'LANGFUSE_BASE_URL')):
                log.info('Langfuse inactive: credentials or base URL missing.')
                return None
            from langfuse import Langfuse
            _client = Langfuse(
                public_key=_settings['LANGFUSE_PUBLIC_KEY'],
                secret_key=_settings['LANGFUSE_SECRET_KEY'],
                base_url=_settings['LANGFUSE_BASE_URL'],
                environment=_settings['LANGFUSE_TRACING_ENVIRONMENT'] or 'development',
                tracing_enabled=True, debug=False, timeout=5,
                mask_otel_spans=_mask_export,
                # Export only this manual instrumentation, never unrelated library spans.
                should_export_span=lambda span: span.instrumentation_scope.name == 'langfuse-sdk',
            )
        except Exception as exc:
            log.warning('Langfuse unavailable (%s); continuing without tracing.', type(exc).__name__)
        finally:
            _initialized = True
    return _client


def capture_content():
    return _true(_settings.get('LANGFUSE_CAPTURE_CONTENT'))


def _clean(value):
    """Defence in depth: never export configured keys, source paths or local paths."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()
                if str(k).lower() not in {'source_path', 'secret_key', 'public_key',
                                          'authorization', 'api_key'}}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, str):
        for key in ('LANGFUSE_SECRET_KEY', 'LANGFUSE_PUBLIC_KEY'):
            secret = _settings.get(key)
            if secret:
                value = value.replace(secret, '[REDACTED]')
        value = re.sub(r'(?i)[a-z]:[\\/][^\s\n\"<>|]*', '[LOCAL_PATH]', value)
        value = re.sub(r'\\\\[^\s\n\"<>|]+', '[LOCAL_PATH]', value)
        return value
    if isinstance(value, Path):
        return value.name
    return value


def _mask_export(*, params):
    """Current SDK export-stage hook; errors cause the SDK to drop the batch."""
    from langfuse.types import MaskOtelSpansResult, OtelSpanPatch
    patches = {}
    for identifier, span in params.spans.items():
        delete, replace = [], {}
        for key, value in span.attributes.items():
            if not capture_content() and key in ('langfuse.observation.input',
                                                'langfuse.observation.output'):
                direction = key.rsplit('.', 1)[-1]
                summary = span.attributes.get(f'langfuse.observation.metadata.{direction}_is_summary')
                if summary not in (True, 'true'):
                    delete.append(key)
                else:
                    replace[key] = _clean(value)
            else:
                cleaned = _clean(value)
                if cleaned != value:
                    replace[key] = cleaned
        patches[identifier] = OtelSpanPatch(delete_attributes=delete, set_attributes=replace)
    return MaskOtelSpansResult(span_patches=patches)


class _Observation:
    def __init__(self, span=None):
        self.span = span

    def record(self, build):
        """Build telemetry lazily inside the failure boundary, only when active."""
        if self.span is None:
            return
        try:
            fields = build()
            for direction in ('input', 'output'):
                summary = fields.pop(f'{direction}_summary', None)
                if not capture_content():
                    fields.pop(direction, None)
                if direction not in fields and summary is not None:
                    fields[direction] = summary
                    fields.setdefault('metadata', {})[f'{direction}_is_summary'] = True
                elif direction in fields:
                    fields.setdefault('metadata', {})[f'{direction}_is_summary'] = False
            self.span.update(**_clean(fields))
        except Exception as exc:
            log.warning('Langfuse observation update skipped (%s).', type(exc).__name__)


@contextmanager
def stage(name, *, kind='span'):
    """Isolate SDK entry/update/exit failures without swallowing application errors."""
    manager, observation = None, _Observation()
    try:
        client = get_client()
        if client is not None:
            candidate = client.start_as_current_observation(name=name, as_type=kind)
            span = candidate.__enter__()
            manager, observation = candidate, _Observation(span)
            observation.record(lambda: {'metadata': {'content_captured': capture_content()}})
    except Exception as exc:
        log.warning('Langfuse observation unavailable (%s).', type(exc).__name__)
    cache_token = _cache_storage.set(observation) if name == 'Cache Storage' else None
    try:
        yield observation
    except BaseException as exc:
        # No exception messages, traceback frames, paths or document content exported.
        observation.record(lambda: {'level': 'ERROR', 'status_message': type(exc).__name__,
                                     'metadata': {'success': False, 'error_type': type(exc).__name__},
                                     'output_summary': {'success': False, 'error_type': type(exc).__name__}})
        raise
    else:
        observation.record(lambda: {'metadata': {'success': True}})
    finally:
        if cache_token is not None:
            _cache_storage.reset(cache_token)
        if manager is not None:
            try:
                # Do not give the SDK private application exceptions to auto-record.
                manager.__exit__(None, None, None)
            except Exception as exc:
                log.warning('Langfuse observation close skipped (%s).', type(exc).__name__)


def observe(name, *, inputs=None, outputs=None, kind='span'):
    """Small decorator for existing method boundaries; arguments/results untouched."""
    def decorate(function):
        @wraps(function)
        def traced(*args, **kwargs):
            with stage(name, kind=kind) as observation:
                if inputs:
                    observation.record(lambda: inputs(*args, **kwargs))
                result = function(*args, **kwargs)
                if outputs:
                    observation.record(lambda: outputs(result, *args, **kwargs))
                return result
        return traced
    return decorate


def evidence(chunks, *, labels=False, content=None):
    keys = ('file_name', 'document_id', 'chunk_index', 'chunk_type', 'page', 'slide',
            'row_number', 'row_numbers', 'ingest_run_id', 'approval_status', 'control_id')
    result = []
    for index, chunk in enumerate(chunks, 1):
        meta = chunk.get('metadata') or {}
        item = {('evidence_id' if labels else 'rank'): meta.get('evidence_id', index),
                'score': chunk.get('score'),
                **{k: meta[k] for k in keys if k in meta}}
        if chunk.get('chunk_id') is not None:
            item['chunk_id'] = str(chunk['chunk_id'])
        item.update({k: chunk[k] for k in ('fusion_score', 'semantic_rank', 'lexical_rank',
                                          'admission') if k in chunk})
        if capture_content() if content is None else content:
            item.update(text=chunk.get('text'), section_path=meta.get('section_path'),
                        content_qualification=meta.get('content_qualification'))
        result.append(item)
    return result


def retrieved_points(points, *, content=None):
    return evidence([{'chunk_id': getattr(point, 'id', None),
        'score': point.score, 'text': (point.payload or {}).get('text', ''),
        'metadata': {k: v for k, v in (point.payload or {}).items() if k != 'text'}}
        for point in points], content=content)


def vector_configuration(vectors):
    if isinstance(vectors, dict):
        return {key: vector_configuration(value) for key, value in vectors.items()}
    return {'dimensions': getattr(vectors, 'size', None),
            'distance': str(getattr(vectors, 'distance', 'not_exposed'))}


def chunk_summary(chunks, tokenizer):
    counts = []
    for index, (text, meta) in enumerate(chunks):
        count = len(tokenizer.encode(text, add_special_tokens=False))
        counts.append(count)
        with stage(f'Chunk {index}') as chunk:
            chunk.record(lambda: {'metadata': {'chunk_index': index, 'token_count': count,
                **{k: v for k, v in meta.items() if k not in ('text', 'source_path', 'section_path')}},
                'input_summary': {'chunk_index': index, 'chunk_type': meta.get('chunk_type')},
                'output_summary': {'chunk_index': index, 'token_count': count},
                'output': {'text': text, 'metadata': meta}})
    summary = {'chunk_count': len(counts), 'total_tokens': sum(counts),
                         'average_tokens': sum(counts) / len(counts) if counts else 0,
                         'maximum_tokens': max(counts, default=0)}
    return {'metadata': summary, 'output_summary': summary}


def embedding_summary(vectors, *, batch):
    from . import config
    rows = list(vectors) if batch else [vectors]
    summary = {'model': config.EMBEDDING_MODEL_NAME,
        'embedding_count': len(rows), 'dimensions': len(rows[0]) if rows else 0,
        'shape': [len(rows), len(rows[0])] if batch and rows else [len(vectors)],
        'normalize_embeddings': True,
        'vectors': [{'chunk_index' if batch else 'query_index': i,
                     'preview': [float(x) for x in row[:4]],
                     'l2_norm': float(sum(float(x) ** 2 for x in row) ** 0.5)}
                    for i, row in enumerate(rows)]}
    return {'metadata': summary, 'output_summary': summary}


def response_summary(result):
    return {'cache_hit': result.get('cache_hit'), 'answer_chars': len(result.get('answer', '')),
            'sources': evidence([{'metadata': s} for s in result.get('sources', [])], labels=True, content=False),
            'source_count': len(result.get('sources', []))}


def final_response(result, *args, **kwargs):
    with stage('Final Response') as response:
        response.record(lambda: {'input_summary': {'stage': 'after_citation_validation',
                'cited_evidence_ids': [s['evidence_id'] for s in result.get('sources', [])]},
            'output': result, 'output_summary': response_summary(result),
            'metadata': {'cache_hit': result.get('cache_hit'),
                         'source_count': len(result.get('sources', [])),
                         'sources': evidence([{'metadata': s} for s in result.get('sources', [])], labels=True),
                         'cited_evidence_ids': [s['evidence_id'] for s in result.get('sources', [])],
                         'retrieval_and_generation_skipped': result.get('cache_hit') is True}})
    return {'output': result, 'output_summary': response_summary(result),
            'metadata': {'cache_hit': result.get('cache_hit')}}


def cache_identifier(key):
    import hashlib
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def cache_write_outcome(status, error_type=None):
    """Record the native write outcome on the existing Cache Storage observation."""
    observation = _cache_storage.get()
    if observation is not None:
        observation.record(lambda: {'output_summary': {'status': status,
            **({'error_type': error_type} if error_type else {})}})


def ollama_metadata(payload):
    usage = {name: payload[key] for name, key in (('input', 'prompt_eval_count'),
             ('output', 'eval_count')) if type(payload.get(key)) is int}
    return {'usage_details': usage, 'metadata': {key: payload[key] for key in (
        'model', 'done', 'done_reason', 'prompt_eval_count', 'eval_count', 'total_duration',
        'load_duration', 'prompt_eval_duration', 'eval_duration') if key in payload}}


def flush():
    """Only at assistant shutdown; SDK handles background export and atexit shutdown."""
    if _client is not None:
        try:
            _client.flush()
        except Exception as exc:
            log.warning('Langfuse flush skipped (%s).', type(exc).__name__)
