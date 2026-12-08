"""Build bounded model prompts and track the physical source lines they expose."""
import json
from itertools import groupby

from cobol_rag.investigation_recovery import recovery_source_evidence, source_address, source_preview_chars, source_row


def pack_observations(payload, instructions, context_window):
    """Evict whole older previews, never replace executable facts with labels.

    Stable result handles remain available for explicit reinspection. The latest
    observation is kept intact; Budget rejects an oversized envelope rather than
    silently deleting the source needed to answer it.
    """
    limit = max(8192, context_window) * 3 - 3500
    omitted = []
    while len(json.dumps(payload, ensure_ascii=False)) + len(instructions) > limit and len(payload.get('observations', [])) > 1:
        old = payload['observations'].pop(0)
        omitted.append(old.get('result', {}).get('result_id'))
    if omitted:
        payload['omitted_observations'] = {'result_ids': omitted,
            'instruction': 'Older previews omitted, not negative evidence. Reinspect a result before using omitted details.'}
    return payload


def compact_source_packet(payload, tools, context_window):
    """Send one bounded source preview, not copies of overlapping tool windows.

    This changes only the model-facing packet. The registered evidence remains
    in tools.evidence for citations, but lines absent from this packet cannot
    be interpreted by the model in this call.
    """
    observations = payload.get('observations', [])
    source_tools = {'source', 'source_range', 'search'}
    source_rows = sum(sum(bool(source_row(row)) for row in obs.get('result', {}).get('rows', []))
                      for obs in observations if obs.get('call', {}).get('tool') in source_tools)
    retained = payload.get('retained_source_evidence', {})
    if not source_rows or (source_rows < 24 and not retained.get('rows')):
        return payload
    # Prefer the same bounded context used for review recovery: paragraph entry
    # branches and contiguous windows around actual search hits. Full rows and
    # original tool results remain available through the executor and debug.
    selected = recovery_source_evidence(tools, max_chars=source_preview_chars(
        context_window, min(10000, max(3500, context_window // 2)), 32000))
    if not selected['rows']:
        return payload
    focused = set()
    source_previews = []
    for obs in reversed(observations):
        if obs.get('call', {}).get('tool') not in source_tools:
            continue
        result = obs.get('result', {})
        if not result.get('rows') and not result.get('omitted_source_spans'):
            continue
        result_rows = result.get('rows', [])
        physical = [row for row in result_rows if source_row(row)]
        # Keep a location the model just explicitly requested in view even
        # when the cached source packet is already full of older evidence.
        narrow = obs['call']['tool'] == 'source_range' and len(physical) <= 20
        fresh = [row for row in physical[:20] if source_address(row) not in focused] if narrow or not focused else []
        focused.update(source_address(row) for row in fresh)
        remaining = [row for row in result_rows if not source_row(row)] + fresh
        if len(remaining) != len(result_rows):
            result['rows'] = remaining
            result['preview_incomplete'] = True
        if result.get('preview_incomplete'):
            addresses = {source_address(row) for row in physical}
            addresses.update((span['program'], span['source_file'], line)
                             for span in result.get('omitted_source_spans', [])
                             for line in range(span['start'], span['end'] + 1))
            source_previews.append((result, addresses))
    selected['rows'] = [row for row in selected['rows'] if source_address(row) not in focused]
    payload['retained_source_evidence'] = selected
    visible = visible_source_addresses(payload)
    for result, addresses in source_previews:
        result['instruction'] = ('This is a source preview. Use retained lines when present or request a narrow '
                                 'source_range for omitted lines.')
        missing = addresses - visible
        result.pop('omitted_source_spans', None)
        if missing:
            result['omitted_source_spans'] = source_spans(missing)
    return payload


def source_spans(addresses):
    """Summarize consecutive physical line addresses without bridging gaps."""
    spans = []
    for (program, source_file), rows in groupby(sorted(addresses), key=lambda addr: addr[:2]):
        for _, run in groupby(enumerate(rows), key=lambda entry: entry[1][2] - entry[0]):
            lines = [address[2] for _, address in run]
            spans.append(dict(program=program, source_file=source_file, start=lines[0], end=lines[-1]))
    return spans


def visible_source_addresses(payload):
    """Count only physical rows present in the model's packed source previews."""
    previews = [payload.get('retained_source_evidence', {}),
                *(obs.get('result', {}) for obs in payload.get('observations', []))]
    return {source_address(row) for preview in previews for row in preview.get('rows', []) if source_row(row)}


def prepare_prompt(payload, tools, instructions, context_window):
    return pack_observations(compact_source_packet(payload, tools, context_window), instructions, context_window)
