"""Append-only events and memory with per-writer ownership."""

from copy import deepcopy
import json
import os
from pathlib import Path

ATTRS = {'diameter_mm','ripeness_score','height_m','scarred'}
RIGHTS = {
    'perception': ATTRS | {'anchor_std_m','visible_ratio','checkable_now'},
    'vlm': {'defects','arbitration_note'},
    'harness': {'status','attempts','picked_order','attrs_frozen'},
}


class Journal:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open('x', encoding='utf-8')
        self.seq = 0

    def append(self, kind, **data):
        event = dict(seq=self.seq, type=kind, **deepcopy(data))
        self.file.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n')
        self.file.flush()
        os.fsync(self.file.fileno())
        self.seq += 1

    def close(self):
        self.file.close()


class Memory:
    def __init__(self, slots, journal):
        self.journal = journal
        self.nodes = {}
        for slot in slots:
            if slot['id'] in self.nodes:
                raise ValueError('Duplicate fruit ID')
            self.nodes[slot['id']] = deepcopy(slot) | dict(status='attached', attempts=0,
                                                         attrs_frozen=True, picked_order=None)
        journal.append('MEMORY_INITIALIZED', nodes=self.nodes)

    def patch(self, actor, id, **values):
        if actor not in RIGHTS or not values.keys() <= RIGHTS[actor]:
            raise PermissionError('Field ownership violation')
        node = self.nodes[id]
        if node['attrs_frozen'] and values.get('attrs_frozen') is False:
            raise PermissionError('Frozen attributes cannot be unlocked in the current episode')
        if actor == 'perception' and node['attrs_frozen'] and values.keys() & ATTRS:
            raise PermissionError('Appearance attributes are frozen')
        self.journal.append('MEMORY_PATCH', actor=actor, id=id, values=values)
        node.update(deepcopy(values))

    def table(self, *, available=False):
        rows = []
        for node in self.nodes.values():
            if available and not (node['status'] == 'attached' and node['attempts'] < 2 and node.get('checkable_now', True)):
                continue
            row = {k: deepcopy(v) for k, v in node.items() if k != 'evidence_crop_b64'}
            if row.get('scarred') is None and isinstance(row.get('defects'), dict) and 'scarred' in row['defects']:
                row['scarred'] = bool(row['defects']['scarred'])
            rows.append(row)
        return rows

    def evidence_crops(self, *, available=False, unchecked_only=False):
        crops = {}
        for slot_id, node in self.nodes.items():
            if available and not (node['status'] == 'attached' and node['attempts'] < 2):
                continue
            if unchecked_only and (node.get('scarred') is not None or isinstance(node.get('defects'), dict)):
                continue
            if node.get('evidence_crop_b64') or node.get('evidence_crop_path'):
                crops[slot_id] = {
                    k: node[k] for k in ('evidence_crop_b64', 'evidence_crop_path') if node.get(k)
                }
        return crops

    @staticmethod
    def replay(path):
        nodes = None
        with Path(path).open() as stream:
            for seq, line in enumerate(stream):
                event = json.loads(line)
                if event['seq'] != seq:
                    raise ValueError('Event sequence gap')
                if event['type'] == 'MEMORY_INITIALIZED':
                    nodes = event['nodes']
                elif event['type'] == 'MEMORY_PATCH':
                    nodes[event['id']].update(event['values'])
        return nodes
