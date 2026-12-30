"""Approximate MSH dose decisions for a virtual protocol comparison.

Source: NHLBI BioLINCC MSH Clinical Protocol, §5.2, §5.4 and Exhibit 5-1.
Counts are interpreted in g/dL and 10^9/L. Calendar visits are biweekly.
Doses are represented exactly in mg/kg/day, without tablet rounding.
"""
import numpy as np


def classify_counts(anc, plt, hb, retic, pretreatment_hb):
    """Return observed toxic and pre-toxic count flags per the protocol."""
    hb_fall = (pretreatment_hb >= 7.0) & (retic < 320.0)
    toxic = ((anc < 2.0) | (plt < 80.0) | ((retic < 80.0) & (hb < 9.0))
             | (hb < 4.5) | (hb_fall & (hb <= 5.0)))
    borderline = ((anc < 2.5) | (plt < 95.0) | ((retic < 95.0) & (hb < 9.0))
                  | (hb_fall & (hb <= 5.3)))
    return toxic, borderline & ~toxic


class MSHDose:
    """Track 12-week cycles and holds, starting with a 15 mg/kg prescription."""

    def __init__(self, n):
        # Integer dose levels in 2.5 mg/kg/day increments.
        self.level = np.full(n, 6, dtype=int)
        self.next_review = np.full(n, 84, dtype=int)
        self.holding = np.zeros(n, dtype=bool)
        self.mtd = np.zeros(n, dtype=bool)
        self.ever_toxic = np.zeros(n, dtype=bool)
        self.blocked_at = np.full(n, 15, dtype=int)
        self.stable_cycles = np.zeros(n, dtype=int)
        self.prior_borderline_review = np.zeros(n, dtype=bool)
        self.toxic_by_level = np.zeros((n, 15), dtype=int)

    @property
    def fraction(self):
        """Delivered prescription relative to the initial 15 mg/kg/day."""
        return self.level / 6.0

    def visit(self, day, due, toxic, borderline):
        """Return masks for new hold and documented recovery at a CBC visit."""
        active = due & ~self.holding & (self.level > 0)
        start = active & toxic
        recovery = due & self.holding & ~toxic
        review = active & ~toxic & ~self.mtd & (day >= self.next_review)
        people = np.flatnonzero(start)
        self.toxic_by_level[people, self.level[people]] += 1
        repeated = self.toxic_by_level[people, self.level[people]] >= 2
        people = people[repeated & ~self.mtd[people]]
        self.blocked_at[people] = np.minimum(self.blocked_at[people], self.level[people])
        self.ever_toxic |= start
        self.stable_cycles[start | recovery] = 0
        self.prior_borderline_review[start | recovery] = False
        self.level[recovery & ~self.mtd] -= 1
        self.next_review[recovery] = day + 84
        self.holding[start] = True
        self.holding[recovery] = False

        self.stable_cycles[review] += 1
        twice_borderline = review & borderline & self.prior_borderline_review
        proposed = np.minimum(self.level + np.where(self.ever_toxic, 1, 2), 14)
        ceiling = np.minimum(self.blocked_at - 1, 14)
        no_increase = review & (self.level >= ceiling)
        self.mtd |= twice_borderline | (no_increase & (self.stable_cycles >= 2))
        escalate = review & ~borderline & ~no_increase
        self.level[escalate] = np.minimum(proposed[escalate], ceiling[escalate])
        self.stable_cycles[escalate] = 0
        self.prior_borderline_review[review] = borderline[review]
        self.next_review[review] = day + 84
        return start, recovery
