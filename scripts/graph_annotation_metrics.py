"""Offline graph audit metrics; no CLI, I/O, APIs, or inferred semantic matches.

Contract: progress returns per_stage and per_sample. Evaluation wrappers return
available, progress, and agreement (None while incomplete), and on success also
per_stage, overall, per_sample, matching_mode, and direction. Pair scores contain
nodes, edges (including per_type), slot_agreement, node_matches, disagreements.
Left is always predicted; right is reference. All ratios use None for an empty
denominator. Overall is a micro sum of sample-stage observations, NOT independent
samples: G2 repeats G1 content. Exact signatures are reproducible indicators, not
semantic IAA. Reviewed scores depend on caller-supplied human alignments; callers
must validate annotation schemas and independently supply frozen adjudicated gold.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import unicodedata

RELATIONS = ('supports', 'contradicts', 'depends_on', 'supersedes')
SLOTS = ('negated', 'modality', 'time_scope', 'condition', 'origin')
CAVEATS = [
    'Small audit sample; no population or cross-track generalization is implied.',
    'G1/G2 are repeated observations, not independent samples; overall sums stage counts.',
    'Strict exact signatures are reproducible indicators, not semantic agreement.',
    'No kappa is computed: there is no fixed universe of negative graph items.',
]


def _stages(stages):
    if isinstance(stages, str):
        stages = ['g1', 'g2'] if stages in ('both', 'all') else [stages]
    else:
        stages = list(stages)
    if not stages or any(s not in ('g1', 'g2') for s in stages) or len(set(stages)) != len(stages):
        raise ValueError('stages must select g1, g2, or both without duplicates')
    return stages


def _index(rows, label):
    result = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f'{label}: each row must be an object')
        aid = row.get('audit_id')
        if not isinstance(aid, str) or not aid.strip() or aid in result:
            raise ValueError(f'{label}: missing/duplicate audit_id {aid!r}')
        result[aid] = row
    return result


def _annotation_index(sources, annotations, label):
    rows = _index(annotations, label)
    if set(rows) - set(sources):
        raise ValueError(f'{label}: unknown audit_ids {sorted(set(rows) - set(sources))}')
    return rows


def progress(sources, annotations, stages):
    """Count only selected stages; absent row/stage is missing, not pending."""
    stages = _stages(stages)
    source_map = _index(sources, 'sources')
    rows = _annotation_index(source_map, annotations, 'annotations')
    counts = {s: dict(total=len(source_map), complete=0, pending=0, missing=0, invalid_status=0)
              for s in stages}
    samples = []
    for aid in source_map:
        statuses = {}
        row_stages = rows.get(aid, {}).get('stages', {})
        for stage in stages:
            if not isinstance(row_stages, dict) or stage not in row_stages:
                status = 'missing'
            else:
                data = row_stages[stage]
                raw = data.get('status') if isinstance(data, dict) else None
                status = raw if raw in ('complete', 'pending') else 'invalid_status'
            statuses[stage] = status
            counts[stage][status] += 1
        samples.append({'audit_id': aid, 'stages': statuses})
    for count in counts.values():
        count['completion_fraction'] = count['complete'] / count['total'] if count['total'] else None
    return {'per_stage': counts, 'per_sample': samples}


def _stats(tp, predicted, reference):
    fp, fn = predicted - tp, reference - tp
    return {'tp': tp, 'fp': fp, 'fn': fn, 'predicted': predicted, 'reference': reference,
            'precision': tp / predicted if predicted else None,
            'recall': tp / reference if reference else None,
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}


def _nodes(nodes, kind, label):
    if kind not in ('gold', 'system'):
        raise ValueError(f'{label}: kind must be gold or system')
    if not isinstance(nodes, list):
        raise ValueError(f'{label}: nodes must be a list')
    key = 'node_id' if kind == 'system' else 'gold_node_id'
    result = {}
    for node in nodes:
        if not isinstance(node, dict):
            raise ValueError(f'{label}: node must be an object')
        nid = node.get(key)
        if not isinstance(nid, str) or not nid.strip() or nid in result:
            raise ValueError(f'{label}: missing/duplicate {key} {nid!r}')
        result[nid] = node
    return result


def _edges(edges, nodes, kind, label):
    if not isinstance(edges, list):
        raise ValueError(f'{label}: edges must be a list')
    id_key = 'edge_id' if kind == 'system' else 'gold_edge_id'
    src_key, dst_key = (('src_node_id', 'dst_node_id') if kind == 'system' else
                        ('src_gold_node_id', 'dst_gold_node_id'))
    result, seen = [], set()
    for edge in edges:
        if not isinstance(edge, dict):
            raise ValueError(f'{label}: edge must be an object')
        eid = edge.get(id_key)
        if not isinstance(eid, str) or not eid.strip() or eid in seen:
            raise ValueError(f'{label}: missing/duplicate {id_key} {eid!r}')
        seen.add(eid)
        src, dst, relation = edge.get(src_key), edge.get(dst_key), edge.get('relation_type')
        if not isinstance(src, str) or not isinstance(dst, str) or src not in nodes or dst not in nodes:
            raise ValueError(f'{label}: edge {eid!r} has unknown endpoints')
        if src == dst:
            raise ValueError(f'{label}: edge {eid!r} is a self edge')
        if relation not in RELATIONS:
            raise ValueError(f'{label}: edge {eid!r} has invalid relation_type {relation!r}')
        result.append((eid, src, dst, relation))
    return result


def _signature(node):
    try:
        spans = tuple(sorted({(s['source_id'], s['start'], s['end']) for s in node['source_spans']}))
        text = ' '.join(unicodedata.normalize('NFKC', node['text']).split())
        return (spans, text) + tuple(node[slot] for slot in SLOTS)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f'invalid gold node signature: {exc}') from exc


def _matches(matches, left, right):
    if not isinstance(matches, list):
        raise ValueError('node_matches must be a list (an empty list is an intentional empty mapping)')
    mapping, seen_right = {}, set()
    for match in matches:
        if not isinstance(match, dict):
            raise ValueError('node_matches entries must be objects')
        lid, rid = match.get('left_node_id'), match.get('right_node_id')
        if not isinstance(lid, str) or not isinstance(rid, str) or lid not in left or rid not in right:
            raise ValueError(f'node_matches contains unknown node IDs: {lid!r}, {rid!r}')
        if lid in mapping or rid in seen_right:
            raise ValueError('node_matches must be one-to-one; repeated left or right node ID')
        mapping[lid] = rid
        seen_right.add(rid)
    return mapping


def _slot_agreement(left, right, mapping, left_kind, right_kind):
    result = {}
    for slot in SLOTS:
        equal = missing = 0
        for lid, rid in mapping.items():
            lk = 'source_type' if slot == 'origin' and left_kind == 'system' else slot
            rk = 'source_type' if slot == 'origin' and right_kind == 'system' else slot
            a, b = left[lid].get(lk), right[rid].get(rk)
            if a is None or b is None:
                missing += 1
            elif type(a) is type(b) and a == b:
                equal += 1
        result[slot] = {'eligible': len(mapping), 'equal': equal, 'missing': missing,
                        'rate': equal / len(mapping) if mapping else None}
    return result


def score_pair(left_nodes, left_edges, right_nodes, right_edges, node_matches=None,
               left_kind='gold', right_kind='gold'):
    """End-to-end typed multiset scores, left predicted and right reference.

    Only gold/gold may default to exact matching. Slots are compared literally
    on reviewed pairs, with missing/None counted against the full paired support.
    Distinct edge IDs may repeat a triple: excess copies are FP (or FN on right).
    """
    left = _nodes(left_nodes, left_kind, 'left')
    right = _nodes(right_nodes, right_kind, 'right')
    le = _edges(left_edges, left, left_kind, 'left')
    re = _edges(right_edges, right, right_kind, 'right')
    if node_matches is None:
        if left_kind != 'gold' or right_kind != 'gold':
            raise ValueError('system comparisons require explicit reviewed node_matches')
        lg, rg = defaultdict(list), defaultdict(list)
        for nid, node in left.items():
            lg[_signature(node)].append(nid)
        for nid, node in right.items():
            rg[_signature(node)].append(nid)
        mapping = {}
        ambiguous_left, ambiguous_right = set(), set()
        for signature, lids in lg.items():
            rids = rg.get(signature, [])
            if rids and (len(lids) > 1 or len(rids) > 1):
                ambiguous_left.update(lids)
                ambiguous_right.update(rids)
            mapping.update(zip(sorted(lids), sorted(rids)))
        if (any(src in ambiguous_left or dst in ambiguous_left for _, src, dst, _ in le)
                or any(src in ambiguous_right or dst in ambiguous_right for _, src, dst, _ in re)):
            raise ValueError('Duplicate node signatures make edge alignment ambiguous; supply reviewed one-to-one --alignment instead of ID-dependent scores')
        mode = 'strict_exact_signature'
    else:
        mapping = _matches(node_matches, left, right)
        mode = 'reviewed_one_to_one'

    def edge_key(src, dst, relation):
        return (relation,) + (tuple(sorted((src, dst))) if relation == 'contradicts' else (src, dst))

    left_keys = [(eid, edge_key(mapping[src], mapping[dst], rel)
                  if src in mapping and dst in mapping else None, rel)
                 for eid, src, dst, rel in le]
    right_keys = [(eid, edge_key(src, dst, rel), rel) for eid, src, dst, rel in re]
    lc = Counter(key for _, key, _ in left_keys if key is not None)
    rc = Counter(key for _, key, _ in right_keys)
    intersection = lc & rc
    per_type = {rel: _stats(sum(n for key, n in intersection.items() if key[0] == rel),
                            sum(r == rel for _, _, r in left_keys),
                            sum(r == rel for _, _, r in right_keys)) for rel in RELATIONS}

    def unmatched(items):
        remaining = intersection.copy()
        result = []
        for eid, key, _ in sorted(items, key=lambda item: item[0]):
            if key is not None and remaining[key]:
                remaining[key] -= 1
            else:
                result.append(eid)
        return result

    left_only = {'node_ids': sorted(set(left) - set(mapping)), 'edge_ids': unmatched(left_keys)}
    right_only = {'node_ids': sorted(set(right) - set(mapping.values())), 'edge_ids': unmatched(right_keys)}
    return {'matching_mode': mode, 'direction': 'left_as_prediction_right_as_reference',
            'nodes': _stats(len(mapping), len(left), len(right)),
            'edges': dict(_stats(sum(intersection.values()), len(le), len(re)), per_type=per_type),
            'slot_agreement': (_slot_agreement(left, right, mapping, left_kind, right_kind)
                               if node_matches is not None else None),
            'node_matches': [{'left_node_id': lid, 'right_node_id': mapping[lid]} for lid in sorted(mapping)],
            'disagreements': {'left_only': left_only, 'right_only': right_only}}


def _identity(rows, label, require=False):
    ids = set()
    for row in rows:
        value = row.get('annotator_id')
        if value is not None and (not isinstance(value, str) or (value and not value.strip())):
            raise ValueError(f'{label}: annotator_id must be a nonempty string when supplied')
        if value:
            ids.add(value)
        elif require:
            raise ValueError(f'{label}: completed annotations require annotator_id')
    if len(ids) > 1:
        raise ValueError(f'{label}: inconsistent annotator_id across rows')
    return next(iter(ids), None)


def _alignments(rows, expected):
    if not isinstance(rows, list):
        raise ValueError('alignments must be a list of reviewed stage records')
    result = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('alignment must be an object')
        aid, stage = row.get('audit_id'), row.get('stage')
        if not isinstance(aid, str) or not isinstance(stage, str):
            raise ValueError('alignment requires audit_id and stage strings')
        key = (aid, stage)
        if key in result:
            raise ValueError(f'duplicate alignment key {key}')
        if key not in expected:
            raise ValueError(f'unexpected alignment key {key}')
        if row.get('status') != 'reviewed':
            raise ValueError(f'alignment {key}: status must be reviewed')
        reviewer = row.get('reviewer_id')
        if not isinstance(reviewer, str) or not reviewer.strip():
            raise ValueError(f'alignment {key}: reviewer_id required')
        if not isinstance(row.get('notes'), str):
            raise ValueError(f'alignment {key}: notes must be a string')
        if not isinstance(row.get('node_matches'), list):
            raise ValueError(f'alignment {key}: node_matches must be a list')
        result[key] = row['node_matches']
    if set(result) != expected:
        raise ValueError(f'incomplete alignment coverage; missing keys {sorted(expected - set(result))}')
    return result


def _complete(report):
    return all(c['complete'] == c['total'] for c in report['per_stage'].values())


def _micro(pairs):
    def summed(items):
        return _stats(sum(x['tp'] for x in items), sum(x['predicted'] for x in items),
                      sum(x['reference'] for x in items))
    result = {'nodes': summed([p['nodes'] for p in pairs]),
              'edges': summed([p['edges'] for p in pairs])}
    result['edges']['per_type'] = {r: summed([p['edges']['per_type'][r] for p in pairs]) for r in RELATIONS}
    reviewed = [p['slot_agreement'] for p in pairs if p['slot_agreement'] is not None]
    result['slot_agreement'] = None
    if reviewed:
        slots = {}
        for slot in SLOTS:
            counts = {k: sum(p[slot][k] for p in reviewed) for k in ('eligible', 'equal', 'missing')}
            counts['rate'] = counts['equal'] / counts['eligible'] if counts['eligible'] else None
            slots[slot] = counts
        result['slot_agreement'] = slots
    return result


def _report(samples, stages, mode, direction):
    return {'available': True, 'matching_mode': mode, 'direction': direction,
            'per_stage': {s: _micro([p for p in samples if p['stage'] == s]) for s in stages},
            'overall': _micro(samples), 'per_sample': samples,
            'aggregation_unit': 'sample_stage; G1/G2 are repeated, not independent',
            'semantic_accuracy_assessed': mode == 'reviewed_one_to_one',
            'caveats': list(CAVEATS)}


def evaluate_annotations(sources, left, right, stages, alignments=None):
    """Gate A-as-prediction/B-as-reference metrics on ALL selected completions.

    Pending output contains progress and availability only, never zero scores.
    Full schema/source-span validation belongs to the caller.
    """
    stages = _stages(stages)
    source_map = _index(sources, 'sources')
    li = _annotation_index(source_map, left, 'left')
    ri = _annotation_index(source_map, right, 'right')
    lid, rid = _identity(left, 'left'), _identity(right, 'right')
    if lid is not None and lid == rid:
        raise ValueError('left and right must not share the same annotator_id')
    reports = {'left': progress(sources, left, stages), 'right': progress(sources, right, stages)}
    expected = {(aid, s) for aid in source_map for s in stages}
    matches = _alignments(alignments, expected) if alignments is not None else None
    base = {'available': False, 'progress': reports, 'agreement': None,
            'direction': 'A_as_prediction_B_as_reference', 'semantic_accuracy_assessed': False,
            'caveats': list(CAVEATS)}
    if not all(_complete(p) for p in reports.values()):
        base['reason'] = 'Both annotators must complete all samples in all selected stages'
        return base
    _identity(left, 'left', require=True)
    _identity(right, 'right', require=True)
    samples = []
    for aid in source_map:
        for stage in stages:
            a, b = li[aid]['stages'][stage], ri[aid]['stages'][stage]
            pair = score_pair(a['nodes'], a['edges'], b['nodes'], b['edges'],
                              matches[(aid, stage)] if matches is not None else None)
            samples.append(dict(pair, audit_id=aid, stage=stage))
    mode = 'reviewed_one_to_one' if matches is not None else 'strict_exact_signature'
    agreement = _report(samples, stages, mode, base['direction'])
    base.update(agreement)
    base['agreement'] = agreement
    return base


def evaluate_system(sources, predictions, gold, stages, alignments):
    """Score system against separately adjudicated gold using reviewed matches.

    Prediction rows may contain the other known stage; selected keys must have
    exact coverage. All supplied predictions undergo ID/edge validation. Gold
    provenance/adjudication is a caller obligation, not inferred by this function.
    """
    stages = _stages(stages)
    source_map = _index(sources, 'sources')
    gi = _annotation_index(source_map, gold, 'gold')
    _identity(gold, 'gold')
    expected = {(aid, s) for aid in source_map for s in stages}
    matches = _alignments(alignments, expected)
    pi = {}
    for row in predictions:
        if not isinstance(row, dict):
            raise ValueError('prediction must be an object')
        aid, stage = row.get('audit_id'), row.get('stage')
        if not isinstance(aid, str) or aid not in source_map or stage not in ('g1', 'g2'):
            raise ValueError('prediction has unknown audit_id or stage')
        key = (aid, stage)
        if key in pi:
            raise ValueError(f'duplicate prediction key {key}')
        nodes = _nodes(row.get('nodes'), 'system', f'prediction {key}')
        _edges(row.get('edges'), nodes, 'system', f'prediction {key}')
        pi[key] = row
    if not expected <= set(pi):
        raise ValueError(f'incomplete prediction coverage; missing keys {sorted(expected - set(pi))}')
    report = progress(sources, gold, stages)
    base = {'available': False, 'progress': {'gold': report}, 'agreement': None,
            'direction': 'system_as_prediction_gold_as_reference', 'semantic_accuracy_assessed': False,
            'gold_requirement': 'Caller supplies separate frozen adjudicated gold', 'caveats': list(CAVEATS)}
    if not _complete(report):
        base['reason'] = 'Adjudicated gold must complete all samples in all selected stages'
        return base
    _identity(gold, 'gold', require=True)
    samples = []
    for aid in source_map:
        for stage in stages:
            pred, ref = pi[(aid, stage)], gi[aid]['stages'][stage]
            pair = score_pair(pred['nodes'], pred['edges'], ref['nodes'], ref['edges'],
                              matches[(aid, stage)], left_kind='system', right_kind='gold')
            samples.append(dict(pair, audit_id=aid, stage=stage))
    agreement = _report(samples, stages, 'reviewed_one_to_one', base['direction'])
    base.update(agreement)
    base['agreement'] = agreement
    return base
