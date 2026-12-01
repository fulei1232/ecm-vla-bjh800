"""Two-source delivery verification from receipts and post-pick observations."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Verdict:
    status: str
    delivered: str | None = None
    missing: tuple[str, ...] = ()
    confidence: str = 'high'
    next_action: str | None = None


def verify(target, approached, basket_confirmed, vacant, uncertain, *, rescanned=False,
           vlm_confirmed_vacancy=None, timed_out=False):
    """Accept new vacancies only. The caller handles lost/collateral attribution and events."""
    vacant, uncertain = set(vacant), set(uncertain)
    if vacant & uncertain:
        raise ValueError('A slot cannot be both vacant and uncertain')
    if not basket_confirmed:
        return Verdict('dropped_or_lost', missing=tuple(sorted(vacant))) if vacant else Verdict(
            'timeout' if timed_out else 'miss')
    if approached == target and target in vacant:
        return Verdict('delivered', delivered=target, missing=tuple(sorted(vacant - {target})))
    if target in uncertain and approached == target:
        if vacant:
            return Verdict('unverified', confidence='low', next_action=None if rescanned else 'rescan')
        if vlm_confirmed_vacancy is True:
            return Verdict('delivered', delivered=target, confidence='medium')
        return Verdict('unverified', confidence='medium', next_action='arbitrate'
                       if vlm_confirmed_vacancy is None else 'check_later')
    if len(vacant) == 1:
        other = next(iter(vacant))
        if other != target and (approached == other or approached == target and target not in uncertain):
            return Verdict('wrong_fruit', delivered=other, confidence='high' if approached == other else 'low')
    return Verdict('unverified', confidence='low', next_action=None if rescanned else 'rescan')


def veto_close(target, approached, nearest_m, second_m):
    return approached is not None and approached != target and nearest_m < 0.06 and second_m - nearest_m > 0.03
