"""Local-first RAG pipeline: parse -> chunk -> embed -> Qdrant -> retrieve -> LLM."""
from __future__ import annotations
import csv, hashlib, logging, re, uuid
from pathlib import Path
from typing import Any
import requests
from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from openpyxl import load_workbook
from pptx import Presentation
from pypdf import PdfReader
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
from . import cache, config, guards, tracing
from .prompt import SYSTEM_PROMPT, build_rag_prompt
from .retrieval import (BM25Index, reciprocal_rank_fusion, select_evidence,
                        admit_refined, select_refined)

log = logging.getLogger(__name__)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class RAGKnowledgeAssistant:
    def __init__(self):
        self.data_dir = Path(config.DATA_DIR)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        log.info('Loading embedding model %s', config.EMBEDDING_MODEL_NAME)
        self.embedder = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
        self.tokenizer = self.embedder.tokenizer
        Path(config.QDRANT_PATH).parent.mkdir(parents=True, exist_ok=True)
        self.qdrant = QdrantClient(path=str(config.QDRANT_PATH))
        self._ensure_collection()
        self._corpus_state = cache.corpus_state(config.QDRANT_PATH, config.QDRANT_COLLECTION_NAME)
        cache_ready = False
        with self._corpus_state.lock:
            self._recover_ingestion()
            try:
                self._corpus_state.generation = cache.corpus_fingerprint(self._index_points())
                cache_ready = True
            except Exception as exc:
                log.warning('Corpus fingerprint unavailable (%s); response cache disabled.', type(exc).__name__)
        self.cache = cache.create_cache(config.CACHE_DB_PATH, config.CACHE_TTL_SECONDS) if config.CACHE_ENABLED and cache_ready else None

    def _corpus(self):
        if not hasattr(self, '_corpus_state'):
            self._corpus_state = cache.CorpusState()
        return self._corpus_state

    def _index_points(self, document_filter=None):
        points, offset = [], None
        while True:
            batch, offset = self.qdrant.scroll(config.QDRANT_COLLECTION_NAME,
                scroll_filter=document_filter, limit=256, offset=offset,
                with_payload=True, with_vectors=True)
            points.extend(batch)
            if offset is None:
                return points

    @tracing.observe('Ingestion Recovery', inputs=lambda self: {'metadata': {
        'pending_recovery': self._corpus().recovery is not None},
        'input_summary': {'pending_recovery': self._corpus().recovery is not None}},
        outputs=lambda result, self: {'output_summary': {
            'pending_recovery': self._corpus().recovery is not None,
            'corpus_generation': self._corpus().generation}})
    def _recover_ingestion(self):
        state = self._corpus()
        recovery = state.recovery
        if recovery is None:
            return
        # Both operations are idempotent. Retry one transient cleanup failure.
        for _ in range(2):
            try:
                if recovery['old_points']:
                    self.qdrant.upsert(collection_name=config.QDRANT_COLLECTION_NAME,
                                       points=recovery['old_points'], wait=True)
                self.qdrant.delete(config.QDRANT_COLLECTION_NAME,
                    points_selector=models.PointIdsList(points=recovery['new_ids']), wait=True)
                restored = self._index_points(recovery['filter'])
                if not cache.points_match(recovery['old_points'], restored):
                    raise RuntimeError('Rollback index verification failed.')
                generation = cache.corpus_fingerprint(self._index_points())
            except Exception as exc:
                log.warning('Index rollback could not be verified (%s); reads remain paused.',
                            type(exc).__name__)
            else:
                state.generation, state.recovery = generation, None
                return
        raise RuntimeError('The index update could not be recovered; queries are paused until recovery succeeds.')

    @tracing.observe('Qdrant Collection', inputs=lambda self: {'metadata': {
        'collection': config.QDRANT_COLLECTION_NAME, 'dimensions': config.EMBEDDING_DIMENSIONS,
        'distance': config.QDRANT_DISTANCE}, 'input_summary': {
            'collection': config.QDRANT_COLLECTION_NAME, 'dimensions': config.EMBEDDING_DIMENSIONS,
            'distance': config.QDRANT_DISTANCE}},
        outputs=lambda result, self: {'output_summary': {
            'collection': config.QDRANT_COLLECTION_NAME, 'status': 'ready'}})
    def _ensure_collection(self):
        name = config.QDRANT_COLLECTION_NAME
        with tracing.stage('Collection Lookup') as collection:
            collection.record(lambda: {'input_summary': {'collection': name}})
            names = {c.name for c in self.qdrant.get_collections().collections}
            collection.record(lambda: {'metadata': {'collection': name, 'exists': name in names},
                'output_summary': {'collection': name, 'exists': name in names}})
        if name not in names:
            self.qdrant.create_collection(collection_name=name, vectors_config=models.VectorParams(
                size=config.EMBEDDING_DIMENSIONS, distance=models.Distance.COSINE))
            return
        info = self.qdrant.get_collection(name)
        vector_config = info.config.params.vectors
        with tracing.stage('Collection Configuration') as collection:
            collection.record(lambda: {'input_summary': {'collection': name}})
            collection.record(lambda: {'metadata': {'collection': name,
                'vectors': tracing.vector_configuration(vector_config)},
                'output_summary': tracing.vector_configuration(vector_config)})
        if isinstance(vector_config, dict):
            sizes = {v.size for v in vector_config.values()}
            if sizes and sizes != {config.EMBEDDING_DIMENSIONS}:
                raise ValueError('Existing Qdrant collection dimension does not match config. Use a new collection name.')
        elif getattr(vector_config, 'size', config.EMBEDDING_DIMENSIONS) != config.EMBEDDING_DIMENSIONS:
            raise ValueError('Existing Qdrant collection dimension does not match config. Use a new collection name.')

    # Each extractor produces small, meaningful units with source location metadata.
    @staticmethod
    def _unit(text, section, kind='paragraph', **extra):
        text = re.sub(r'\s+', ' ', str(text)).strip()
        return {'text': text, 'section_path': section, 'chunk_type': kind, **extra} if text else None

    def _pdf_page_units(self, text: str, page_no: int) -> list[dict]:
        """Keep the PMO severity matrix's complete rows and column meanings together."""
        # In the ITSM table, pypdf reads the ≤ glyph after the value and semicolon.
        # The rendered source places it before the initial-response number.
        text = re.sub(r'\b(Initial response)\s+(\d+)\s+(elapsed|working)\s+(mins?|hours?);\s*≤',
                      r'\1 ≤\2 \3 \4;', text, flags=re.I)
        row_matches = list(re.finditer(r'(?m)^RSK-0[1-4]\b', text))
        table_matches = list(re.finditer(r'Table 10\.1\s*[—-]\s*Risk and Issue Severity and Escalation Matrix', text, re.I))
        if len(row_matches) != 4 or not table_matches:
            item = self._unit(text, 'PDF content', page=page_no)
            return [item] if item else []
        table_start = table_matches[-1].start()
        if table_start > row_matches[0].start():
            item = self._unit(text, 'PDF content', page=page_no)
            return [item] if item else []
        output = []
        lead = self._unit(text[:table_start], 'PDF content', page=page_no)
        if lead: output.append(lead)
        header = text[table_start:row_matches[0].start()].strip()
        for index, match in enumerate(row_matches):
            end = row_matches[index + 1].start() if index + 1 < len(row_matches) else len(text)
            if index == len(row_matches) - 1:
                tail = re.search(r'(?m)^Personnel Risk Alignment\b', text[match.start():end])
                if tail: end = match.start() + tail.start()
            row = self._unit(header + '\n' + text[match.start():end],
                             'Table 10.1 — Risk and Issue Severity and Escalation Matrix',
                             'table_row', page=page_no, control_id=match.group())
            if row: output.append(row)
        remainder = self._unit(text[end:], 'PDF content', page=page_no)
        if remainder: output.append(remainder)
        return output

    @tracing.observe('Extraction', inputs=lambda self, path: {'metadata': {
        'file_name': path.name, 'format': path.suffix.lower()},
        'input_summary': {'file_name': path.name, 'format': path.suffix.lower()}},
        outputs=lambda result, self, path: {'metadata': {'extracted_units': len(result)},
                                          'output_summary': {'extracted_units': len(result)},
                                          'output': result})
    def _extract(self, path: Path) -> list[dict]:
        ext, out = path.suffix.lower(), []
        if ext == '.pdf':
            for page_no, page in enumerate(PdfReader(str(path)).pages, 1):
                for block in re.split(r'\n\s*\n', page.extract_text() or ''):
                    out.extend(self._pdf_page_units(block, page_no))
        elif ext == '.docx':
            doc, heading = DocxDocument(str(path)), 'Document body'
            for para in doc.paragraphs:
                text = para.text.strip()
                if not text: continue
                style = (para.style.name or '').lower() if para.style else ''
                if 'heading' in style or style.startswith('title'):
                    heading = text
                    out.append(self._unit(text, heading, 'heading'))
                else: out.append(self._unit(text, heading))
            for ti, table in enumerate(doc.tables, 1):
                headers = []
                for ri, row in enumerate(table.rows, 1):
                    vals = [c.text.strip().replace('\n', ' ') for c in row.cells]
                    if not any(vals): continue
                    if ri == 1:
                        headers = vals
                        text = 'Table headers: ' + ' | '.join(vals)
                    else:
                        text = ' | '.join(f'{headers[i] if i < len(headers) and headers[i] else f"Column {i+1}"}: {v}' for i, v in enumerate(vals))
                    out.append(self._unit(text, f'Table {ti}', 'table_row', row_number=ri))
        elif ext == '.xlsx':
            wb = load_workbook(path, read_only=True, data_only=True)
            try:
                for ws in wb.worksheets:
                    headers = []
                    for ri, row in enumerate(ws.iter_rows(values_only=True), 1):
                        vals = ['' if v is None else str(v).strip() for v in row]
                        if not any(vals): continue
                        if ri == 1:
                            headers = vals
                            text = f'Worksheet: {ws.title}. Column headers: ' + ' | '.join(vals)
                            out.append(self._unit(text, ws.title, 'table_header', row_number=ri))
                        else:
                            text = ' | '.join(f'{headers[i] if i < len(headers) and headers[i] else f"Column {i+1}"}: {v}' for i, v in enumerate(vals) if v)
                            if text: out.append(self._unit(text, ws.title, 'table_row', row_number=ri))
            finally: wb.close()
        elif ext == '.csv':
            with path.open(encoding='utf-8-sig', newline='') as f:
                for ri, row in enumerate(csv.DictReader(f), 2):
                    text = ' | '.join(f'{k}: {v.strip()}' for k, v in row.items() if k and v and str(v).strip())
                    item = self._unit(text, 'CSV records', 'table_row', row_number=ri)
                    if item: out.append(item)
        elif ext in {'.html', '.htm'}:
            soup = BeautifulSoup(path.read_text(encoding='utf-8', errors='replace'), 'html.parser')
            for el in soup(['script', 'style', 'noscript']): el.decompose()
            heading = 'HTML content'
            for el in soup.find_all(['h1','h2','h3','h4','p','li']):
                text = el.get_text(' ', strip=True)
                if not text: continue
                if el.name.startswith('h'):
                    heading = text; out.append(self._unit(text, heading, 'heading'))
                else: out.append(self._unit(text, heading))
            for ti, table in enumerate(soup.find_all('table'), 1):
                headers = []
                for ri, row in enumerate(table.find_all('tr'), 1):
                    vals = [c.get_text(' ', strip=True) for c in row.find_all(['th','td'])]
                    if not any(vals): continue
                    if ri == 1:
                        headers = vals; text = 'Table headers: ' + ' | '.join(vals)
                    else: text = ' | '.join(f'{headers[i] if i < len(headers) and headers[i] else f"Column {i+1}"}: {v}' for i,v in enumerate(vals))
                    out.append(self._unit(text, f'HTML table {ti}', 'table_row', row_number=ri))
        elif ext == '.pptx':
            for si, slide in enumerate(Presentation(str(path)).slides, 1):
                title = slide.shapes.title.text.strip() if slide.shapes.title and slide.shapes.title.text else f'Slide {si}'
                parts = []
                for shape in slide.shapes:
                    if getattr(shape, 'has_text_frame', False) and shape.text.strip() != title:
                        parts.append(shape.text.strip())
                    if getattr(shape, 'has_table', False):
                        for row in shape.table.rows: parts.append(' | '.join(c.text.strip() for c in row.cells))
                item = self._unit(f'Slide title: {title}\n' + '\n'.join(parts), title, 'slide', slide=si)
                if item: out.append(item)
        else:
            raise ValueError(f'Unsupported file format: {ext}')
        return out

    @tracing.observe('Split Large Unit', inputs=lambda self, unit: {'metadata': {
        'chunk_type': unit.get('chunk_type'), 'max_tokens': config.CHUNK_MAX_TOKENS},
        'input': unit, 'input_summary': {'chunk_type': unit.get('chunk_type'),
            'max_tokens': config.CHUNK_MAX_TOKENS}},
        outputs=lambda result, self, unit: {'metadata': {'pieces': len(result)}, 'output': result,
            'output_summary': {'pieces': len(result)}})
    def _split_large_unit(self, unit: dict) -> list[dict]:
        max_tokens = int(config.CHUNK_MAX_TOKENS)
        ids = self.tokenizer.encode(unit['text'], add_special_tokens=False)
        if len(ids) <= max_tokens: return [unit]
        overlap = min(int(config.CHUNK_OVERLAP_TOKENS), max_tokens // 4)
        step = max(1, max_tokens - overlap)
        result = []
        for start in range(0, len(ids), step):
            piece = self.tokenizer.decode(ids[start:start+max_tokens], skip_special_tokens=True).strip()
            if piece: result.append({**unit, 'text': piece})
            if start + max_tokens >= len(ids): break
        return result

    @tracing.observe('Chunking', inputs=lambda self, units: {'metadata': {'extracted_units': len(units)},
        'input_summary': {'extracted_units': len(units)}, 'input': units},
        outputs=lambda result, self, units: tracing.chunk_summary(result, self.tokenizer))
    def _chunk(self, units: list[dict]) -> list[tuple[str, dict]]:
        """Pack prose by token budget; keep table rows and slides as standalone chunks."""
        max_tokens = int(config.CHUNK_MAX_TOKENS)
        output, buffer = [], []
        def flush():
            nonlocal buffer
            if not buffer: return
            text = '\n'.join(x['text'] for x in buffer).strip()
            sections = list(dict.fromkeys(x['section_path'] for x in buffer if x.get('section_path')))
            meta = {'section_path': ' > '.join(sections),
                    'chunk_type': buffer[0].get('chunk_type','paragraph'),
                    'page': buffer[0].get('page'), 'slide': buffer[0].get('slide'),
                    'row_numbers': [x['row_number'] for x in buffer if x.get('row_number') is not None] or None}
            output.append((text, {k:v for k,v in meta.items() if v is not None}))
            buffer = []
        for original in units:
            for unit in self._split_large_unit(original):
                kind = unit.get('chunk_type')
                count = len(self.tokenizer.encode(unit['text'], add_special_tokens=False))
                if kind in {'table_row','slide','table_header'}:
                    flush(); output.append((unit['text'], {k:v for k,v in unit.items() if k != 'text'})); continue
                if buffer and (kind == 'heading' or
                               unit.get('page') != buffer[-1].get('page') or
                               (unit.get('section_path') != buffer[-1].get('section_path')
                                and buffer[-1].get('chunk_type') != 'heading')):
                    flush()
                buffered_count = sum(len(self.tokenizer.encode(x['text'], add_special_tokens=False)) for x in buffer)
                if buffer and buffered_count + count > max_tokens: flush()
                buffer.append(unit)
        flush()
        return [(text, meta) for text, meta in output if text]

    @staticmethod
    def _approval_status(filename: str, text: str) -> str:
        """Classify explicit document status, not illustrative content in a row."""
        low = text.lower()
        if re.search(r'version.{0,20}\(draft\)', low):
            return 'draft'
        if 'proposed policy, currently pending approval' in low:
            return 'pending_approval'
        if 'proposed operating baseline' in low:
            return 'proposed'
        if re.search(r'effective date.{0,35}pending approval', low):
            return 'effective_date_pending_approval'
        return 'not_specified'

    @staticmethod
    def _content_qualification(text: str) -> str | None:
        low = text.lower()
        if 'illustrative impact criteria' in low and 'authoritative' in low:
            return 'Impact criteria are illustrative; response and escalation targets are authoritative.'
        if 'illustrative' in low or 'sample record' in low:
            return 'Contains illustrative or sample content; check the scope in the source text.'
        if 'pending approval' in low or 'proposed' in low:
            return 'Contains a proposed or pending item; check the scope in the source text.'
        return None

    @tracing.observe('Document Ingestion', inputs=lambda self, file_path: {'metadata': {
        'file_name': Path(file_path).name, 'format': Path(file_path).suffix.lower()},
        'input_summary': {'file_name': Path(file_path).name, 'format': Path(file_path).suffix.lower()}},
        outputs=lambda result, self, file_path: {'metadata': result, 'output_summary': result})
    def ingest_file(self, file_path: str | Path) -> dict:
        with self._corpus().lock:
            self._recover_ingestion()
            return self._ingest_file(file_path)

    def _ingest_file(self, file_path: str | Path) -> dict:
        path = Path(file_path).resolve()
        if not path.is_file(): raise FileNotFoundError(path)
        if path.suffix.lower() not in config.SUPPORTED_EXTENSIONS: raise ValueError(f'Unsupported file: {path.suffix}')
        source_hash = _sha256(path)
        units = self._extract(path)
        if not units: return {'file_name': path.name, 'status': 'no_text', 'chunks': 0}
        chunks = self._chunk(units)
        with tracing.stage('Embedding Generation', kind='embedding') as embedding:
            embedding.record(lambda: {'model': config.EMBEDDING_MODEL_NAME,
                'metadata': {'input_chunks': len(chunks)},
                'input_summary': {'model': config.EMBEDDING_MODEL_NAME, 'input_chunks': len(chunks)},
                'input': [t for t, _ in chunks]})
            vectors = self.embedder.encode([t for t,_ in chunks], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
            embedding.record(lambda: tracing.embedding_summary(vectors, batch=True))
        document_id, version = path.stem, source_hash[:12]
        document_status = self._approval_status(path.name, ' '.join(u['text'] for u in units[:5]))
        run_id = str(uuid.uuid4())
        with tracing.stage('Qdrant Point Construction') as construction:
            construction.record(lambda: {'input_summary': {'collection': config.QDRANT_COLLECTION_NAME,
                'document_id': document_id, 'ingest_run_id': run_id, 'chunk_count': len(chunks),
                'embedding_shape': list(vectors.shape)}})
            points = []
            for i, ((text, meta), vector) in enumerate(zip(chunks, vectors)):
                payload = {'text': text, 'file_name': path.name, 'document_id': document_id,
                           'source_path': str(path), 'source_hash': source_hash, 'source_version': version,
                           'index_version': config.INDEX_VERSION, 'ingest_run_id': run_id,
                           'chunk_index': i, 'approval_status': document_status,
                           'content_qualification': self._content_qualification(text), **meta}
                payload = {k:v for k,v in payload.items() if v is not None}
                points.append(models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, f'{document_id}:{run_id}:{i}')),
                                                 vector=vector.tolist(), payload=payload))
            construction.record(lambda: {'metadata': {'collection': config.QDRANT_COLLECTION_NAME,
                'document_id': document_id, 'ingest_run_id': run_id, 'points': [
                    {'point_id': str(p.id), 'chunk_index': p.payload['chunk_index'],
                     'vector_dimensions': len(p.vector), 'payload_fields': sorted(p.payload),
                     'payload_types': {k: type(v).__name__ for k, v in p.payload.items()}}
                    for p in points], 'point_count': len(points)},
                'output': {'points': [{'point_id': str(p.id), 'payload': p.payload,
                    'vector_preview': p.vector[:4]} for p in points]},
                'output_summary': {'point_count': len(points), 'points': [
                    {'point_id': str(p.id), 'chunk_index': p.payload['chunk_index'],
                     'vector_dimensions': len(p.vector), 'payload_fields': sorted(p.payload)}
                    for p in points]}})
        document_filter = models.Filter(must=[models.FieldCondition(
            key='document_id', match=models.MatchValue(value=document_id))])
        with tracing.stage('Snapshot Previous Points') as snapshot:
            snapshot.record(lambda: {'input_summary': {'collection': config.QDRANT_COLLECTION_NAME,
                'document_id': document_id}})
            old_points = [models.PointStruct(id=p.id, payload=p.payload, vector=p.vector)
                          for p in self._index_points(document_filter)]
            snapshot.record(lambda: {'metadata': {'previous_count': len(old_points),
                'document_id': document_id, 'point_ids': [str(p.id) for p in old_points]},
                'output_summary': {'previous_count': len(old_points), 'point_ids': [str(p.id) for p in old_points]}})
        old_ids = [p.id for p in old_points]
        state = self._corpus()
        state.recovery = {'old_points': old_points, 'new_ids': [p.id for p in points],
                          'filter': document_filter}
        # Insert and verify the replacement before retiring any existing points.
        try:
            with tracing.stage('Qdrant Upsert') as upsert:
                upsert.record(lambda: {'input_summary': {'collection': config.QDRANT_COLLECTION_NAME,
                    'point_ids': [str(p.id) for p in points], 'wait': True}})
                self.qdrant.upsert(collection_name=config.QDRANT_COLLECTION_NAME, points=points, wait=True)
                upsert.record(lambda: {'metadata': {'wait': True, 'completed': True,
                    'point_count': len(points), 'ingest_run_id': run_id},
                    'output_summary': {'returned_without_error': True, 'point_count': len(points)}})
            with tracing.stage('Verify Inserted Points') as verification:
                verification.record(lambda: {'input_summary': {'expected_count': len(points),
                    'ingest_run_id': run_id, 'point_ids': [str(p.id) for p in points]}})
                inserted = self.qdrant.retrieve(config.QDRANT_COLLECTION_NAME, [p.id for p in points], with_payload=True)
                if len(inserted) != len(points) or any(p.payload.get('ingest_run_id') != run_id for p in inserted):
                    raise RuntimeError('Replacement index verification failed; existing points were preserved.')
                verification.record(lambda: {'metadata': {'expected': len(points),
                    'verified': len(inserted), 'ingest_run_id': run_id},
                    'output_summary': {'verified_count': len(inserted), 'run_verified': True}})
            with tracing.stage('Retire Previous Points') as retirement:
                retirement.record(lambda: {'input_summary': {'collection': config.QDRANT_COLLECTION_NAME,
                    'point_ids': old_ids}})
                if old_ids:
                    self.qdrant.delete(config.QDRANT_COLLECTION_NAME,
                                       points_selector=models.PointIdsList(points=old_ids), wait=True)
                retirement.record(lambda: {'metadata': {'retired_count': len(old_ids)},
                    'output_summary': {'retired_count': len(old_ids),
                        'status': 'returned_without_error' if old_ids else 'skipped_no_previous_points'}})
            with tracing.stage('Verify Final State') as verification:
                verification.record(lambda: {'input_summary': {'document_id': document_id,
                    'expected_count': len(points)}})
                remaining = self.qdrant.count(config.QDRANT_COLLECTION_NAME, count_filter=document_filter, exact=True).count
                if remaining != len(points) or not cache.points_match(points, self._index_points(document_filter)):
                    raise RuntimeError(f'Indexed {len(points)} replacement points but found {remaining} for {document_id}; verification failed.')
                generation = cache.corpus_fingerprint(self._index_points())
                verification.record(lambda: {'metadata': {'final_document_count': remaining,
                    'expected': len(points), 'corpus_generation': generation},
                    'output_summary': {'final_document_count': remaining,
                        'points_match': True, 'corpus_generation': generation}})
        except Exception as original:
            try:
                self._recover_ingestion()
            except Exception:
                original.add_note('Index rollback is incomplete; queries will retry recovery before reading.')
            raise
        with tracing.stage('Publish Corpus and Invalidate Cache') as publication:
            publication.record(lambda: {'input_summary': {'corpus_generation': generation,
                'cache_present': self.cache is not None}})
            state.generation, state.recovery = generation, None
            if self.cache is not None:
                self.cache.clear()
            publication.record(lambda: {'metadata': {'corpus_generation': state.generation,
                'cache_present': self.cache is not None}, 'output_summary': {
                    'corpus_generation': state.generation,
                    'cache_clear': 'attempted' if self.cache is not None else 'skipped_unavailable'}})
        return {'file_name': path.name, 'status': 'indexed', 'source_version': version,
                'extracted_units': len(units), 'chunks': len(points), 'previous_chunks': len(old_ids)}

    def ingest_directory(self, directory: str | Path | None = None) -> list[dict]:
        folder = Path(directory) if directory else self.data_dir
        if not folder.exists(): raise FileNotFoundError(f'Data directory not found: {folder}')
        results = []
        for path in sorted(folder.rglob('*')):
            if path.is_file() and path.suffix.lower() in config.SUPPORTED_EXTENSIONS:
                try: results.append(self.ingest_file(path))
                except Exception as exc:
                    log.exception('Failed to ingest %s', path)
                    results.append({'file_name': path.name, 'status': 'error', 'error': str(exc)})
        return results

    def _cache_key(self, question: str) -> str:
        state = self._corpus()
        return cache._cache_key(question, corpus_generation=state.generation, corpus_id=state.identity)

    
    def _retrieve_access_records(self, question: str) -> list[dict] | None:
        """Exact register rows; None leaves ordinary semantic retrieval unchanged."""
        tokens = re.findall(r'(?<![\w-])ACC-\d[\w-]*', question, flags=re.I)
        explicit_records = {token.upper() for token in re.findall(
            r'\b(?:access|vendor)[ _-]+records?(?:[ _-]+id)?\b\s*[:#]?\s*(ACC-\d[\w-]*)', question, re.I)}
        # Two-digit ACC controls belong to PMO unless explicitly called records.
        requested = list(dict.fromkeys(token.upper() for token in tokens
            if token.upper() in explicit_records or not re.fullmatch(r'ACC-\d{2}', token, re.I)))
        if not requested:
            return None
        matches = {ident: [] for ident in requested}
        offset = None
        while True:
            points, offset = self.qdrant.scroll(config.QDRANT_COLLECTION_NAME,
                scroll_filter=models.Filter(must=[
                    models.FieldCondition(key='section_path', match=models.MatchValue(value='Vendor Access Register')),
                    models.FieldCondition(key='chunk_type', match=models.MatchValue(value='table_row')),
                ]), limit=256, offset=offset, with_payload=True, with_vectors=False)
            for point in points:
                payload = point.payload or {}
                text = str(payload.get('text', ''))
                identity = re.search(r'(?:^|\|)\s*Access_Record_ID\s*:\s*(ACC-[\w-]+)\s*(?=\||$)', text, re.I)
                if identity and identity.group(1).upper() in matches:
                    matches[identity.group(1).upper()].append({
                        'text': text, 'metadata': {k: v for k, v in payload.items() if k != 'text'},
                        'score': None})  # Identity matching has no cosine score.
            if offset is None:
                break
        if any(len(rows) != 1 for rows in matches.values()):
            return []  # Missing or ambiguous IDs must never fall back to another row.
        return [matches[ident][0] for ident in requested]

    @tracing.observe('Semantic Retrieval', kind='retriever',
        inputs=lambda self, vector: {'input_summary': {'collection': config.QDRANT_COLLECTION_NAME,
            'top_k': config.RETRIEVAL_TOP_K, 'threshold': config.RETRIEVAL_MIN_SCORE,
            'query_embedding': tracing.embedding_summary(vector, batch=False)['metadata']}},
        outputs=lambda result, self, vector: {'metadata': {'final_count': len(result),
            'evidence': tracing.evidence(result)}, 'output': {'final_count': len(result),
                'evidence': tracing.evidence(result)}, 'output_summary': {
                    'final_count': len(result), 'evidence': tracing.evidence(result, content=False)}})
    def _retrieve(self, vector: list[float]) -> list[dict]:
        with tracing.stage('Qdrant Retrieval') as retrieval:
            retrieval.record(lambda: {'metadata': {'collection': config.QDRANT_COLLECTION_NAME,
                'top_k': config.RETRIEVAL_TOP_K}, 'input_summary': {
                    'collection': config.QDRANT_COLLECTION_NAME, 'top_k': config.RETRIEVAL_TOP_K,
                    'threshold': config.RETRIEVAL_MIN_SCORE, 'with_payload': True,
                    'query_embedding': tracing.embedding_summary(vector, batch=False)['metadata']}})
            result = self.qdrant.query_points(
                collection_name=config.QDRANT_COLLECTION_NAME,
                query=vector,
                limit=int(config.RETRIEVAL_TOP_K),
                with_payload=True
            )

            chunks = []

            for point in result.points:
                payload = point.payload or {}

                chunks.append({
                    'text': str(payload.get('text', '')),
                    'metadata': {
                        k: v for k, v in payload.items() if k != 'text'
                    },
                    'score': float(point.score)
                    if point.score is not None else None
                })

       
        
            # Log retrieved chunks before filtering.
            for chunk in chunks:
                logging.info(
                    "RETRIEVAL | score=%.4f | source=%s | section=%s",
                    chunk["score"] if chunk["score"] is not None else -1.0,
                    chunk["metadata"].get("file_name", "Unknown"),
                    chunk["metadata"].get("section_path", "Unknown"),
                )

            retrieval.record(lambda: {'metadata': {'initial_count': len(chunks),
                'hits': tracing.evidence(chunks)}, 'output': {'initial_count': len(chunks),
                    'hits': tracing.retrieved_points(result.points)}, 'output_summary': {
                        'initial_count': len(chunks), 'hits': tracing.retrieved_points(result.points, content=False)}})

        # Keep only chunks that meet the configured threshold.
        initial_candidates = chunks
        with tracing.stage('Score Filtering') as filtering:
            filtering.record(lambda: {'metadata': {'threshold': config.RETRIEVAL_MIN_SCORE,
                'before_count': len(chunks), 'rejected': tracing.evidence([c for c in chunks
                    if c['score'] is None or c['score'] < config.RETRIEVAL_MIN_SCORE])},
                'input': {'threshold': config.RETRIEVAL_MIN_SCORE, 'candidates': tracing.evidence(chunks)},
                'input_summary': {'threshold': config.RETRIEVAL_MIN_SCORE,
                    'initial_count': len(chunks), 'candidates': tracing.evidence(chunks, content=False)}})
            chunks = [
                chunk
                for chunk in chunks
                if chunk["score"] is not None
                and chunk["score"] >= config.RETRIEVAL_MIN_SCORE
            ]

            filtering.record(lambda: {'metadata': {'after_count': len(chunks)},
                'output': {'accepted_count': len(chunks), 'accepted': tracing.evidence(chunks),
                    'rejected': tracing.evidence([c for c in initial_candidates
                        if c['score'] is None or c['score'] < config.RETRIEVAL_MIN_SCORE])},
                'output_summary': {'accepted_count': len(chunks),
                    'accepted': tracing.evidence(chunks, content=False),
                    'rejected': tracing.evidence([c for c in initial_candidates
                        if c['score'] is None or c['score'] < config.RETRIEVAL_MIN_SCORE], content=False)}})

        # A title alone can outrank the paragraph that contains its rule.
        # Add only the immediately following chunk from the same indexed run.
        original_chunks = chunks
        with tracing.stage('Heading Expansion') as expansion:
            expansion.record(lambda: {'input': {'candidates': tracing.evidence(chunks)},
                'input_summary': {'candidates': tracing.evidence(chunks, content=False),
                    'lookup_fields': ['document_id', 'ingest_run_id', 'chunk_index'],
                    'following_chunk_offset': 1}})
            seen = {(c['metadata'].get('document_id'), c['metadata'].get('ingest_run_id'),
                     c['metadata'].get('chunk_index')) for c in chunks}
            expanded = []
            for chunk in chunks:
                expanded.append(chunk)
                meta = chunk['metadata']
                if meta.get('chunk_type') != 'heading' or meta.get('chunk_index') is None:
                    continue
                key = (meta.get('document_id'), meta.get('ingest_run_id'), meta['chunk_index'] + 1)
                if not all(key) or key in seen:
                    continue
                next_filter = models.Filter(must=[
                    models.FieldCondition(key='document_id', match=models.MatchValue(value=key[0])),
                    models.FieldCondition(key='ingest_run_id', match=models.MatchValue(value=key[1])),
                    models.FieldCondition(key='chunk_index', match=models.MatchValue(value=key[2])),
                ])
                with tracing.stage('Following Chunk Lookup') as following_lookup:
                    following_lookup.record(lambda: {'input_summary': {
                        'document_id': key[0], 'ingest_run_id': key[1], 'chunk_index': key[2], 'limit': 1}})
                    following, _ = self.qdrant.scroll(config.QDRANT_COLLECTION_NAME,
                                                      scroll_filter=next_filter, limit=1, with_payload=True)
                    following_lookup.record(lambda: {'metadata': {'document_id': key[0],
                        'ingest_run_id': key[1], 'requested_chunk_index': key[2],
                        'found': len(following), 'score_inherited_from_heading': True},
                        'output': {'found': len(following), 'chunks': [p.payload for p in following],
                            'inherited_score': chunk['score']},
                        'output_summary': {'found': len(following), 'chunk_index': key[2],
                            'inherited_score': chunk['score']}})
                if following:
                    payload = following[0].payload or {}
                    expanded.append({'text': str(payload.get('text', '')),
                                     'metadata': {k: v for k, v in payload.items() if k != 'text'},
                                     'score': chunk['score']})
                    seen.add(key)
            chunks = expanded

            expansion.record(lambda: {'metadata': {'method': 'metadata_lookup',
                'before_count': len(original_chunks), 'final_count': len(chunks), 'added': tracing.evidence(
                    [c for c in chunks if c not in original_chunks])},
                'output': {'method': 'metadata_lookup', 'final_count': len(chunks),
                    'added': tracing.evidence([c for c in chunks if c not in original_chunks]),
                    'expanded': tracing.evidence(chunks), 'score_inherited_from_heading': True},
                'output_summary': {'method': 'metadata_lookup', 'final_count': len(chunks),
                    'added': tracing.evidence([c for c in chunks if c not in original_chunks], content=False),
                    'expanded': tracing.evidence(chunks, content=False), 'score_inherited_from_heading': True}})

        logging.info(
            "RETRIEVAL SUMMARY | threshold=%.2f | kept=%d",
            config.RETRIEVAL_MIN_SCORE,
            len(chunks),
        )

        return chunks



    @tracing.observe('Experimental Hybrid Retrieval', kind='retriever',
        inputs=lambda self, question, vector: {'metadata': {
            'collection': config.QDRANT_COLLECTION_NAME, 'top_k': config.RETRIEVAL_TOP_K,
            'candidate_limit': config.HYBRID_CANDIDATES, 'threshold': config.HYBRID_MIN_SCORE,
            'rrf_constant': config.HYBRID_RRF_CONSTANT, 'lexical_weight': config.HYBRID_LEXICAL_WEIGHT},
            'input': {'question': question}, 'input_summary': {'collection': config.QDRANT_COLLECTION_NAME,
                'top_k': config.RETRIEVAL_TOP_K, 'threshold': config.HYBRID_MIN_SCORE,
                'query_embedding': tracing.embedding_summary(vector, batch=False)['metadata']}},
        outputs=lambda result, self, question, vector: {'metadata': {
            'mode': 'hybrid', 'final_count': len(result), 'evidence': tracing.evidence(result),
            'semantic': tracing.evidence(self._last_retrieval_trace['semantic']),
            'lexical': tracing.evidence(self._last_retrieval_trace['lexical']),
            'rejected': tracing.evidence([c for c in self._last_retrieval_trace['fused']
                if c.get('score') is None or c['score'] < config.HYBRID_MIN_SCORE]),
            'eligible_count': len(self._last_retrieval_trace['eligible'])},
            'output': {'final_count': len(result), 'evidence': tracing.evidence(result)},
            'output_summary': {'final_count': len(result), 'evidence': tracing.evidence(result, content=False)}})
    def _retrieve_hybrid(self, question: str, vector: list[float]) -> list[dict]:
        """Read existing payloads, fuse BM25/vector ranks, and cap final evidence."""
        corpus, offset = [], None
        while True:
            points, offset = self.qdrant.scroll(config.QDRANT_COLLECTION_NAME,
                limit=256, offset=offset, with_payload=True, with_vectors=False)
            for point in points:
                payload = point.payload or {}
                corpus.append({'chunk_id': str(point.id), 'text': str(payload.get('text', '')),
                               'metadata': {k: v for k, v in payload.items() if k != 'text'}})
            if offset is None:
                break
        # Rebuild in memory from the current stored corpus; no persistent lexical cache.
        lexical = BM25Index(corpus).search(question, config.HYBRID_CANDIDATES)
        hits = self.qdrant.query_points(config.QDRANT_COLLECTION_NAME, query=vector,
            limit=config.HYBRID_CANDIDATES, with_payload=True).points
        lookup = {c['chunk_id']: c for c in corpus}
        semantic = [{**lookup[str(p.id)], 'score': float(p.score)} for p in hits]
        scores = {c['chunk_id']: c['score'] for c in semantic}
        extra_ids = [c['chunk_id'] for c in lexical if c['chunk_id'] not in scores]
        if extra_ids:
            extra = self.qdrant.query_points(config.QDRANT_COLLECTION_NAME, query=vector,
                query_filter=models.Filter(must=[models.HasIdCondition(has_id=extra_ids)]),
                limit=len(extra_ids), with_payload=False).points
            scores.update({str(p.id): float(p.score) for p in extra})
        lexical = [{**c, 'score': scores.get(c['chunk_id'])} for c in lexical]
        fused = reciprocal_rank_fusion(semantic, lexical, config.HYBRID_RRF_CONSTANT,
                                       config.HYBRID_LEXICAL_WEIGHT)
        eligible = [c for c in fused if c.get('score') is not None
                    and c['score'] >= config.HYBRID_MIN_SCORE]
        selected = select_evidence(eligible, corpus, config.RETRIEVAL_TOP_K)
        self._last_retrieval_trace = {'semantic': semantic, 'lexical': lexical,
                                     'fused': fused, 'eligible': eligible, 'selected': selected}
        log.info('HYBRID RETRIEVAL | corpus=%d semantic=%d lexical=%d eligible=%d sent=%d',
                 len(corpus), len(semantic), len(lexical), len(eligible), len(selected))
        return selected

    @tracing.observe('Experimental Refined Hybrid Retrieval', kind='retriever',
        inputs=lambda self, question, vector: {'metadata': {
            'threshold': config.HYBRID_MIN_SCORE, 'admission': config.REFINED_ADMISSION,
            'selection': config.REFINED_SELECTION}, 'input': {'question': question},
            'input_summary': {'threshold': config.HYBRID_MIN_SCORE,
                'admission': config.REFINED_ADMISSION, 'selection': config.REFINED_SELECTION}},
        outputs=lambda result, self, question, vector: {'metadata': {
            'mode': 'refined_hybrid', 'final_count': len(result), 'evidence': tracing.evidence(result)},
            'output': {'final_count': len(result), 'evidence': tracing.evidence(result)},
            'output_summary': {'final_count': len(result), 'evidence': tracing.evidence(result, content=False)}})
    def _retrieve_refined(self, question: str, vector: list[float]) -> list[dict]:
        """Reuse current hybrid candidates; refine only admission and selection."""
        self._retrieve_hybrid(question, vector)
        trace = self._last_retrieval_trace
        corpus, offset = [], None
        while True:
            points, offset = self.qdrant.scroll(config.QDRANT_COLLECTION_NAME,
                limit=256, offset=offset, with_payload=True, with_vectors=False)
            for point in points:
                payload = point.payload or {}
                corpus.append({'chunk_id': str(point.id), 'text': str(payload.get('text', '')),
                               'metadata': {k: v for k, v in payload.items() if k != 'text'}})
            if offset is None:
                break
        admitted, decisions = admit_refined(question, trace['fused'], corpus, trace['lexical'],
            config.HYBRID_MIN_SCORE, config.REFINED_ADMISSION)
        selected = select_refined(question, admitted, corpus, config.RETRIEVAL_TOP_K,
                                  config.REFINED_SELECTION)
        missing_scores = [c['chunk_id'] for c in selected if c.get('score') is None]
        if missing_scores:
            scored = self.qdrant.query_points(config.QDRANT_COLLECTION_NAME, query=vector,
                query_filter=models.Filter(must=[models.HasIdCondition(has_id=missing_scores)]),
                limit=len(missing_scores), with_payload=False).points
            scores = {str(p.id): float(p.score) for p in scored}
            selected = [{**c, 'score': scores.get(c['chunk_id'], c.get('score'))} for c in selected]
        self._last_retrieval_trace = {**trace, 'admission_decisions': decisions,
                                     'eligible': admitted, 'selected': selected}
        log.info('REFINED RETRIEVAL | admitted=%d lexical_exceptions=%d sent=%d',
                 len(admitted), sum(c['admission'] == 'lexical_confidence' for c in admitted), len(selected))
        return selected

    def _generate(self, question: str, chunks: list[dict]) -> str:
        """Send the actual retrieved evidence to Ollama once and return its text."""
        with tracing.stage('Prompt Construction') as prompt:
            user_prompt = build_rag_prompt(question, chunks)
            url = config.OLLAMA_BASE_URL.rstrip('/') + '/api/chat'
            body = {'model': config.OLLAMA_MODEL_NAME,
                    'messages': [{'role': 'system', 'content': SYSTEM_PROMPT},
                                 {'role': 'user', 'content': user_prompt}],
                    'stream': False,
                    'think' : False,
                    'options': {'temperature': config.LLM_TEMPERATURE,
                                'num_ctx': config.LLM_NUM_CTX,
                                'num_predict': config.LLM_MAX_TOKENS}}
            prompt.record(lambda: {'input': {'question': question, 'evidence': chunks},
                'output': body, 'metadata': {'prompt_version': config.PROMPT_VERSION,
                    'evidence': tracing.evidence(chunks, labels=True), 'evidence_count': len(chunks)},
                'input_summary': {'question_chars': len(question), 'evidence_count': len(chunks),
                    'evidence': tracing.evidence(chunks, labels=True, content=False)},
                'output_summary': {'prompt_version': config.PROMPT_VERSION, 'model': body['model'],
                    'message_roles': [m['role'] for m in body['messages']], 'options': body['options'],
                    'stream': body['stream'], 'think': body['think'], 'evidence_count': len(chunks)}})
        with tracing.stage('Qwen3 Generation', kind='generation') as generation:
            generation.record(lambda: {'model': body['model'], 'input': body['messages'],
                'model_parameters': body['options'],
                'input_summary': {'model': body['model'], 'options': body['options'],
                    'message_roles': [m['role'] for m in body['messages']], 'evidence_count': len(chunks)},
                'metadata': {'endpoint': '/api/chat', 'stream': body['stream'], 'think': body['think']}})
            try:
                response = requests.post(url, json=body, timeout=(5, 180))
                response.raise_for_status()
                payload = response.json()
                generation.record(lambda: tracing.ollama_metadata(payload))
                message = payload.get('message') or {}
                log.debug(
                    'Ollama response metadata: status=%s model=%s done=%s done_reason=%s '
                    'prompt_eval_count=%s eval_count=%s fields=%s message_fields=%s '
                    'content_chars=%s thinking_chars=%s',
                    response.status_code, payload.get('model'), payload.get('done'),
                    payload.get('done_reason'), payload.get('prompt_eval_count'),
                    payload.get('eval_count'), sorted(payload), sorted(message),
                    len(message.get('content') or ''), len(message.get('thinking') or ''),
                )
                answer = (message.get('content') or '').strip()
                if not answer:
                    raise RuntimeError('Ollama returned an empty response.')
                generation.record(lambda: {'output': answer, 'output_summary': {
                    'answer_chars': len(answer), 'done': payload.get('done'),
                    'done_reason': payload.get('done_reason'), 'prompt_eval_count': payload.get('prompt_eval_count'),
                    'eval_count': payload.get('eval_count')}})
                return answer
            except requests.RequestException as exc:
                raise RuntimeError(f'Cannot reach Ollama at {url}. Details: {exc}') from exc

    @staticmethod
    def _sources(chunks: list[dict], cited_evidence_ids: set[int]) -> list[dict]:
        sources = []

        for index, chunk in enumerate(chunks, start=1):
            if index not in cited_evidence_ids:
                continue

            metadata = chunk.get('metadata') or {}

            source = {
                key: metadata.get(key)
                for key in (
                    'file_name',
                    'document_id',
                    'section_path',
                    'page',
                    'slide',
                    'row_number',
                    'row_numbers',
                    'control_id',
                    'approval_status',
                    'content_qualification',
                    'chunk_index'
                )
                if metadata.get(key) is not None
            }
            source['evidence_id'] = index
            sources.append(source)

        return sources

    

    @guards.protect_input
    @tracing.observe('RAG Question Answering', inputs=lambda self, question: {
        'input': {'question': question}, 'metadata': {'question_chars': len(question),
            'prompt_version': config.PROMPT_VERSION, 'retrieval_mode': config.RETRIEVAL_MODE},
        'input_summary': {'question_chars': len(question), 'prompt_version': config.PROMPT_VERSION,
            'retrieval_mode': config.RETRIEVAL_MODE}},
        outputs=tracing.final_response)
    def ask(self, question: str) -> dict:
        state = self._corpus()
        with state.lock:
            self._recover_ingestion()
            generation = state.generation
            result = self._ask(question)
            if state.generation != generation:
                raise RuntimeError('The indexed documents changed during the request; please ask again.')
            return result

    def _ask(self, question: str) -> dict:
        question = question.strip()
        if not question:
            raise ValueError('Question cannot be empty.')
        key = self._cache_key(question)
        with tracing.stage('Cache Lookup') as lookup:
            lookup.record(lambda: {'metadata': {'enabled': config.CACHE_ENABLED,
                'cache_present': self.cache is not None}, 'input_summary': {'operation': 'get',
                    'key_identifier': tracing.cache_identifier(key), 'enabled': config.CACHE_ENABLED,
                    'cache_present': self.cache is not None, 'ttl_seconds': config.CACHE_TTL_SECONDS}})
            if config.CACHE_ENABLED and self.cache is not None:
                cached = self.cache.get(key)
                lookup.record(lambda: {'metadata': {'cache_hit': bool(cached),
                    'retrieval_and_generation_skipped': bool(cached)}, 'output_summary': {
                        'cache_hit': bool(cached), 'retrieval_and_generation_skipped': bool(cached)}})
                if cached:
                    return guards.validate_cached(question, cached, self.qdrant)
            else:
                lookup.record(lambda: {'metadata': {'cache_hit': False,
                    'lookup_skipped': True, 'reason': 'disabled_or_unavailable'},
                    'output_summary': {'cache_hit': False, 'status': 'skipped_disabled_or_unavailable'}})
        with tracing.stage('Query Embedding', kind='embedding') as embedding:
            embedding.record(lambda: {'model': config.EMBEDDING_MODEL_NAME,
                'input': question, 'input_summary': {'model': config.EMBEDDING_MODEL_NAME,
                    'query_chars': len(question), 'normalize_embeddings': True}})
            query_vector = self.embedder.encode(
                question, normalize_embeddings=True, convert_to_numpy=True,
                show_progress_bar=False).tolist()
            embedding.record(lambda: tracing.embedding_summary(query_vector, batch=False))
        if config.RETRIEVAL_MODE not in {'semantic', 'hybrid', 'refined_hybrid'}:
            raise ValueError('RAG_RETRIEVAL_MODE must be semantic, hybrid or refined_hybrid.')
        chunks = self._retrieve_access_records(question)
        if chunks is None:
            if config.RETRIEVAL_MODE == 'refined_hybrid':
                chunks = self._retrieve_refined(question, query_vector)
            elif config.RETRIEVAL_MODE == 'hybrid':
                chunks = self._retrieve_hybrid(question, query_vector)
            else:
                chunks = self._retrieve(query_vector)
        if not chunks:
            return {'answer': 'I could not find relevant evidence in the indexed documents to answer this reliably.',
                    'sources': [], 'cache_hit': False}
        answer = self._generate(question, chunks)
        if not guards.validate_output(question, answer, {
                index: {'text': chunk['text'], 'metadata': {
                    k: v for k, v in chunk.get('metadata', {}).items() if k != 'source_path'}}
                for index, chunk in enumerate(chunks, 1)}):
            return {'answer': guards.OUTPUT_REFUSAL, 'sources': [], 'cache_hit': False}
        reference_tokens = re.findall(r'\[Evidence[^\]]*\]', answer, flags=re.I)
        cited_ids = {int(value) for value in re.findall(
            r'\[Evidence\s+(\d+)\]', answer, flags=re.I)}
        if any(not re.fullmatch(r'\[Evidence\s+\d+\]', token, flags=re.I)
               for token in reference_tokens):
            answer = 'I could not verify the evidence references in the model response.'
            sources = []
        elif cited_ids and not re.sub(r'\[Evidence\s+\d+\]', '', answer,
                                      flags=re.I).strip():
            answer = 'I could not verify a substantive answer from the model response.'
            sources = []
        elif not cited_ids:
            # A clear abstention needs no citation; a factual answer does.
            if not re.match(
                    r'(?i)^(?:i cannot establish a reliable answer from the supplied evidence|'
                    r'(?:it )?cannot be determined from the supplied documents)',
                    answer):
                answer = 'I could not verify a source-attributed answer from the retrieved evidence.'
            sources = []
        elif any(index < 1 or index > len(chunks) for index in cited_ids):
            answer = 'I could not verify the evidence references in the model response.'
            sources = []
        else:
            sources = self._sources(chunks, cited_ids)
        with tracing.stage('Cache Storage') as storage:
            storage.record(lambda: {'input_summary': {'operation': 'set',
                'key_identifier': tracing.cache_identifier(key), 'enabled': config.CACHE_ENABLED,
                'cache_present': self.cache is not None, 'ttl_seconds': config.CACHE_TTL_SECONDS},
                'output_summary': {'status': 'attempted_unconfirmed' if config.CACHE_ENABLED
                    and self.cache is not None else 'skipped_disabled_or_unavailable'}})
            if config.CACHE_ENABLED and self.cache is not None:
                self.cache.set(key, answer, sources)
            storage.record(lambda: {'metadata': {'enabled': config.CACHE_ENABLED,
                'cache_present': self.cache is not None}})
        return {'answer': answer, 'sources': sources, 'cache_hit': False}

    def close(self):
        self.qdrant.close()
        tracing.flush()
