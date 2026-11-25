"""Select the v3.1 identity, requesting the reverse judgement only if decisive."""

from collections import defaultdict
from math import isfinite


def annotate_candidates(candidates, fisher_rows, llm_weight, score, adjudicate):
    """Callbacks take one original candidate or an identity-sorted list of cards.

    adjudicate yields validated identity selections in forward/reverse order.
    The second selection is consumed only when it can change the final identity.
    API/validation errors propagate. ABSTAIN is a biological decision.
    """
    if not candidates or not 0 <= llm_weight <= 1:
        raise ValueError("Expected generated candidates and a weight in [0,1]")
    rows = {
        r["candidate_identity"]: dict(r, llm_present=False, generator_rank=999)
        for r in fisher_rows
    }
    groups = defaultdict(list)
    for candidate in candidates:
        groups[candidate["candidate_identity"]].append(candidate)

    scores = {}

    def scored(candidate):
        rank = candidate["candidate_rank"]
        if rank not in scores:
            value = score(candidate)
            if isinstance(value, bool) or not isfinite(value) or not 0 <= value <= 100:
                raise ValueError("Invalid candidate plausibility score")
            scores[rank] = value
        return scores[rank]

    def representative(group):
        return min(group, key=lambda c: (-scored(c), c["candidate_rank"]))

    for identity, group in groups.items():
        if len({c["pred"] for c in group}) > 1:
            best = representative(group)
        else:
            best = min(group, key=lambda c: c["candidate_rank"])
        row = rows.setdefault(
            identity,
            dict(
                candidate_identity=identity,
                fisher_present=False,
                fisher_score=0.0,
                pred_ids=best["pred_ids"],
            ),
        )
        row.update(
            llm_present=True, pred=best["pred"], generator_rank=best["candidate_rank"]
        )

    def ordering(i, plausibility, rank):
        value = (
            llm_weight * (plausibility / 100.0)
            + (1 - llm_weight) * rows[i]["fisher_score"]
        )
        return (-value, not rows[i]["llm_present"], rank, i)

    pessimistic, optimistic = {}, {}

    def measure(i):
        best = representative(groups[i])
        rows[i]["generator_rank"] = best["candidate_rank"]
        pessimistic[i] = optimistic[i] = ordering(
            i, scored(best), best["candidate_rank"]
        )

    for i, row in rows.items():
        if i not in groups:
            pessimistic[i] = optimistic[i] = ordering(i, 0, 999)
        elif all(c["candidate_rank"] in scores for c in groups[i]):
            measure(i)
        else:
            ranks = [c["candidate_rank"] for c in groups[i]]
            pessimistic[i] = ordering(i, 0, max(ranks))
            optimistic[i] = ordering(i, 100, min(ranks))

    certified = None

    def fallback(first=None):
        # Stop as soon as the winner is certain, or the first choice cannot win.
        nonlocal certified
        while certified is None:
            lower = min(pessimistic.values())
            leader = lower[-1]
            if all(i == leader or lower <= bound for i, bound in optimistic.items()):
                certified = leader
            elif first is not None and leader != first and lower < optimistic[first]:
                return None
            else:
                measure(
                    min(
                        bound
                        for i, bound in optimistic.items()
                        if bound != pessimistic[i]
                    )[-1]
                )
        return certified

    significant = sorted(
        (r for r in fisher_rows if r["p_adj"] < 0.05),
        key=lambda r: (-r["fisher_score"], r["candidate_identity"]),
    )
    pool = set(groups) | {r["candidate_identity"] for r in significant[:3]}
    if not significant:
        pool.add(fallback())
    cards = [rows[i] for i in sorted(pool)]
    choices = []
    skipped = None
    if len(cards) == 1:
        selected, path = cards[0]["candidate_identity"], "single_candidate"
        skipped = "single_candidate"
    else:
        decisions = iter(adjudicate(cards))

        def take_decision():
            try:
                choice = next(decisions)
            except StopIteration as exc:
                raise ValueError("Missing requested judgement") from exc
            if choice not in pool and choice != "ABSTAIN":
                raise ValueError("Judgement selected an unknown identity")
            choices.append(choice)
            return choice

        first = take_decision()
        if first == "ABSTAIN":
            selected, path = fallback(), "abstention_fallback"
            skipped = "first_abstained"
        elif first == fallback(first):
            selected, path = first, "first_matches_fallback"
            skipped = "first_matches_fallback"
        else:
            reverse = take_decision()
            if reverse == first:
                selected, path = first, "agreement"
            elif reverse == "ABSTAIN":
                selected, path = fallback(), "abstention_fallback"
            else:
                selected, path = fallback(), "order_disagreement_fallback"
    complete = pessimistic == optimistic
    ranked = (
        sorted(rows, key=pessimistic.get)
        if complete
        else ([certified] if certified else [])
    )
    return dict(
        selected_identity=selected,
        prediction=rows[selected]["pred"],
        decision_path=path,
        choices=choices,
        reverse_skip_reason=skipped,
        shortlist=sorted(pool),
        individual_scores=scores,
        fallback_computed=certified is not None,
        fallback_winner=certified,
        fallback_ranking_complete=complete,
        fallback_ranking=[
            dict(
                identity=i,
                score=-pessimistic[i][0]
                if pessimistic[i][0] == optimistic[i][0]
                else None,
                score_lower=-pessimistic[i][0],
                score_upper=-optimistic[i][0],
            )
            for i in ranked
        ],
    )
