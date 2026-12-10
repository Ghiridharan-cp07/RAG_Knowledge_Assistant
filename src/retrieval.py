"""In-memory BM25 and rank fusion over unchanged stored Qdrant chunks."""
from collections import Counter
import math
import re


# Retrieval-only normalization; stored text and prompt text are never rewritten.
STOP_WORDS = frozenset('a an the and or of to in for from on at by with is are was were be been being do does did what which who whom when where how can may must should it its this that these those as while per'.split())


def lexical_tokens(text):
    text = re.sub(r'\b([a-z]{2,})\s*-\s*(\d+)\b', r'\1-\2', text.casefold())
    return [word for word in re.findall(r'[\w]+(?:[-][\w]+)*', text)
            if word not in STOP_WORDS]


class BM25Index:
    """Okapi BM25 with positive smoothed IDF, k1=1.5 and b=0.75."""
    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks = {str(chunk['chunk_id']): chunk for chunk in chunks}
        self.counts = {key: Counter(lexical_tokens(c['text'])) for key, c in self.chunks.items()}
        self.lengths = {key: sum(count.values()) for key, count in self.counts.items()}
        self.average = sum(self.lengths.values()) / max(1, len(self.lengths)) or 1
        self.df = Counter(token for counts in self.counts.values() for token in counts)
        self.k1, self.b = k1, b

    def search(self, query, limit):
        terms = set(lexical_tokens(query))
        result = []
        n = len(self.chunks)
        for key, counts in self.counts.items():
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * self.lengths[key] / self.average)
            for term in sorted(terms):
                tf = counts.get(term, 0)
                if tf:
                    idf = math.log1p((n - self.df[term] + 0.5) / (self.df[term] + 0.5))
                    score += idf * tf * (self.k1 + 1) / (tf + norm)
            if score > 0:
                result.append({**self.chunks[key], 'lexical_score': score})
        return sorted(result, key=lambda c: (-c['lexical_score'], str(c['chunk_id'])))[:limit]


def reciprocal_rank_fusion(semantic, lexical, constant=60, lexical_weight=1.0):
    """Fuse ranks, never add incomparable cosine and BM25 scores."""
    if constant < 0 or lexical_weight <= 0:
        raise ValueError('RRF constant must be nonnegative and lexical weight positive.')
    result = {}
    for name, candidates, weight in (('semantic', semantic, 1.0), ('lexical', lexical, lexical_weight)):
        seen = set()
        for rank, chunk in enumerate(candidates, 1):
            key = str(chunk['chunk_id'])
            if key in seen:
                continue
            seen.add(key)
            item = result.setdefault(key, {**chunk, 'fusion_score': 0.0})
            item[f'{name}_rank'] = rank
            if name == 'lexical':
                item['lexical_score'] = chunk['lexical_score']
            item['fusion_score'] += weight / (constant + rank)
    return sorted(result.values(), key=lambda c: (-c['fusion_score'], str(c['chunk_id'])))


def select_evidence(ranked, corpus, limit):
    """Bound heading expansion by the final evidence budget, preserving metadata."""
    lookup = {(c['metadata'].get('document_id'), c['metadata'].get('ingest_run_id'),
               c['metadata'].get('chunk_index')): c for c in corpus}
    selected, seen = [], set()
    for chunk in ranked:
        if len(selected) >= limit:
            break
        if str(chunk['chunk_id']) in seen:
            continue
        items = [chunk]
        meta = chunk['metadata']
        title_only = ' '.join(chunk['text'].split()) == ' '.join(str(meta.get('section_path', '')).split())
        if meta.get('chunk_type') == 'heading' and title_only and meta.get('chunk_index') is not None:
            following = lookup.get((meta.get('document_id'), meta.get('ingest_run_id'), meta['chunk_index'] + 1))
            if following and str(following['chunk_id']) not in seen:
                following = {**following, 'score': chunk.get('score'),
                             'expanded_from': str(chunk['chunk_id'])}
                items = [chunk, following] if limit - len(selected) >= 2 else [following]
        for item in items:
            key = str(item['chunk_id'])
            if key not in seen:
                selected.append(item)
                seen.add(key)
    return selected


def confidence_tokens(text):
    """Matching features only; neither BM25 rankings nor evidence text changes."""
    words = []
    for token in lexical_tokens(text):
        parts = token.split('-') if '-' in token and not any(c.isdigit() for c in token) else [token]
        words.extend(word[:-1] if len(word) > 4 and word.endswith('s') and not word.endswith('ss') else word
                     for word in parts)
    return set(words)


class LexicalConfidence:
    def __init__(self, query, corpus, lexical):
        self.df = Counter(word for c in corpus for word in confidence_tokens(c['text']))
        self.query = {w for w in confidence_tokens(query) if self.df[w]}
        self.weights = {w: math.log1p(len(corpus) / self.df[w]) for w in self.query}
        self.identifiers = {w for w in self.query if any(c.isalpha() for c in w) and any(c.isdigit() for c in w)}
        self.top_score = max((c.get('lexical_score', 0) for c in lexical), default=0)

    def features(self, chunk):
        matches = self.query & confidence_tokens(chunk['text'])
        weight = sum(self.weights.values())
        identifiers = matches & self.identifiers
        return {'matched_terms': sorted(matches),
                'weighted_coverage': sum(self.weights[w] for w in matches) / weight if weight else 0,
                'identifier_matches': sorted(identifiers),
                'rare_identifier': any(self.df[w] <= 3 and len(w) >= 5 for w in identifiers),
                'relative_bm25': (chunk.get('lexical_score', 0) / self.top_score) if self.top_score else 0}


def admit_refined(query, fused, corpus, lexical, minimum=.65, strategy='balanced'):
    """Keep the vector gate; permit only bounded, corroborated lexical exceptions."""
    if strategy not in {'strict', 'balanced'}:
        raise ValueError('Unknown refined admission strategy.')
    floor, rank_limit, relative = ((.62, 10, .5) if strategy == 'strict' else (.60, 25, .4))
    confidence = LexicalConfidence(query, corpus, lexical)
    admitted, decisions = [], []
    for chunk in fused:
        features = confidence.features(chunk)
        score = chunk.get('score')
        rank = chunk.get('lexical_rank')
        normal = score is not None and score >= minimum
        matched = len(features['matched_terms'])
        corroborated = (features['weighted_coverage'] >= .6 and matched >= 2
                        and (matched >= 3 or bool(features['identifier_matches'])))
        # A rare complete record/control identifier is distinct from a generic keyword.
        rare = features['rare_identifier'] and rank is not None and rank <= 5 and features['relative_bm25'] >= .8
        exception = (score is not None and score >= floor and rank is not None and rank <= rank_limit
                     and features['relative_bm25'] >= relative and (corroborated or rare))
        reason = 'cosine' if normal else 'lexical_confidence' if exception else 'rejected'
        item = {**chunk, 'admission': reason, 'confidence': features}
        decisions.append(item)
        if normal or exception:
            admitted.append(item)
    return admitted, decisions


def navigation_only(chunk):
    meta, text = chunk['metadata'], chunk['text'].strip()
    title = ' '.join(text.split()) == ' '.join(str(meta.get('section_path', '')).split())
    return ((meta.get('chunk_type') == 'heading' and title)
            or meta.get('chunk_type') == 'table_header'
            or text.startswith('Table headers:')
            or bool(re.fullmatch(r'Section:\s*[^|]+\|\s*Title:\s*[^|]+', text, re.I)))


def select_refined(query, admitted, corpus, limit, strategy='compact'):
    """Select content once; retain its existing heading context through metadata."""
    if strategy not in {'compact', 'coverage'}:
        raise ValueError('Unknown refined selection strategy.')
    confidence = LexicalConfidence(query, corpus, admitted)
    lookup = {(c['metadata'].get('document_id'), c['metadata'].get('ingest_run_id'),
               c['metadata'].get('chunk_index')): c for c in corpus}
    candidates, seen = [], set()
    for rank, original in enumerate(admitted, 1):
        chunk = original
        if navigation_only(chunk):
            meta = chunk['metadata']
            if meta.get('chunk_type') != 'heading' or meta.get('chunk_index') is None:
                continue
            following = lookup.get((meta.get('document_id'), meta.get('ingest_run_id'), meta['chunk_index'] + 1))
            if (not following or navigation_only(following)
                    or confidence.features(following)['weighted_coverage'] < confidence.features(chunk)['weighted_coverage']):
                continue
            chunk = {**following, 'score': following.get('score'), 'expanded_from': str(chunk['chunk_id']),
                     'expansion_parent_score': chunk.get('score'), 'admission': 'heading_context',
                     'fusion_score': chunk.get('fusion_score', 0)}
        identity = str(chunk['chunk_id'])
        if identity in seen:
            continue
        seen.add(identity)
        coverage = confidence.features(chunk)['weighted_coverage']
        selection_score = chunk.get('fusion_score', 0) + (.05 * coverage if strategy == 'coverage' else 0)
        candidates.append({**chunk, 'selection_score': selection_score, 'admitted_rank': rank})
    if strategy == 'coverage':
        candidates.sort(key=lambda c: (-c['selection_score'], c['admitted_rank'], str(c['chunk_id'])))
    return candidates[:max(0, limit)]
