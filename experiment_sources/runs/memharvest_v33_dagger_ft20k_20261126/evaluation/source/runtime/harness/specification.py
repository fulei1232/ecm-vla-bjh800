"""Declarative apple selection constrained to a fixed table of perceived slots."""

from operator import eq, ge, gt, le, lt


FIELDS = ('diameter_mm', 'ripeness_score', 'height_m', 'scarred')
OPERATORS = {'eq': eq, 'ge': ge, 'gt': gt, 'le': le, 'lt': lt}


def object_schema(properties):
    return {'type': 'object', 'properties': properties, 'required': list(properties), 'additionalProperties': False}


FILTER = object_schema({'field': {'enum': list(FIELDS)}, 'op': {'enum': list(OPERATORS)},
                        'value': {'type': ['number', 'boolean']}})
RANK = object_schema({'field': {'enum': list(FIELDS[:-1])}, 'direction': {'enum': ['asc', 'desc']}})
IDS = {'type': 'array', 'items': {'type': 'string'}}
GROUP = object_schema({
    'count': {'anyOf': [{'type': 'integer', 'minimum': 0, 'maximum': 6}, {'const': 'all'}]},
    'mode': {'enum': ['exact', 'at_most']},
    'where': {'type': 'array', 'items': FILTER},
    'rank': {'type': 'array', 'maxItems': 1, 'items': RANK},
    'ids': IDS,
    'relax_where': {'type': 'array', 'items': FILTER},
})
SPEC_SCHEMA = object_schema({'groups': {'type': 'array', 'minItems': 1, 'maxItems': 6, 'items': GROUP},
                             'exclude_ids': IDS})


def solve(spec, slots):
    """Return ordered choices and group deficits after schema validation."""
    queues, deficits = solve_groups(spec, slots)
    return [id for queue in queues for id in queue], deficits


def solve_groups(spec, slots):
    """Return each group's ordered choices, reserving later named slots from free choices."""
    by_id = {slot['id']: slot for slot in slots}
    if len(by_id) != len(slots):
        raise ValueError('Duplicate slot IDs in the perception table')
    referenced = set(spec['exclude_ids']) | {slot for group in spec['groups'] for slot in group['ids']}
    if unknown := referenced - by_id.keys():
        raise ValueError(f'Unknown slot IDs: {sorted(unknown)}')
    used = set(spec['exclude_ids'])
    choices = []
    deficits = []

    def matches(slot, filters):
        for clause in filters:
            field, op, value = clause['field'], clause['op'], clause['value']
            if (field == 'scarred') != isinstance(value, bool) or (field == 'scarred' and op != 'eq'):
                raise ValueError(f'Invalid filter for {field}')
            observed = slot[field]
            if observed is None or not OPERATORS[op](observed, value):
                return False
        return True

    groups = spec['groups']
    for index, group in enumerate(groups):
        ids = list(dict.fromkeys(group['ids'])) if group['ids'] else sorted(by_id)
        reserved = set()
        if not group['ids'] and not group['rank']:
            reserved = {id for later in groups[index+1:] if later['count'] != 0 for id in later['ids']}
        candidates = [by_id[slot] for slot in ids if slot not in used and slot not in reserved]
        if group['rank']:
            rank = group['rank'][0]
            field = rank['field']
            candidates = [slot for slot in candidates if slot[field] is not None]
            candidates.sort(key=lambda slot: slot[field], reverse=rank['direction'] == 'desc')
        chosen = [slot['id'] for slot in candidates if matches(slot, group['where'])]
        quantity = group['count']
        if quantity != 'all':
            if len(chosen) < quantity and group['relax_where']:
                chosen_ids = set(chosen)
                chosen.extend(slot['id'] for slot in candidates
                              if slot['id'] not in chosen_ids and matches(slot, group['relax_where']))
            chosen = chosen[:quantity]
        used.update(chosen)
        choices.append(chosen)
        deficits.append(0 if quantity == 'all' or group['mode'] == 'at_most' else quantity - len(chosen))
    return choices, deficits
