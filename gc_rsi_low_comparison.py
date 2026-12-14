"""Extend the frozen GC comparison with RSI <= 35/40/45/50 at either stage.
Retain all original execution rules; write separate results.
"""
from itertools import product
import gc_rsi_di_comparison as base

def main():
    old = dict(base.BANDS)
    low = {f"RSI<={n}": (0, n) for n in (35,40,45,50)}
    base.BANDS = {**old, **low}
    base.PREFIX = "gc_rsi_low_comparison"
    rules = [("A","DI22.5","DI17.5"), ("G","none","none")]
    for r in low:
        rules.extend([("B",r,"DI17.5"), ("C","DI22.5",r),
                      ("E",r,"none"), ("F","none",r)])
    rules.extend(("D",a,b) for a,b in product(base.BANDS, repeat=2)
                 if a in low or b in low)
    assert len(rules) == len(set(rules)) == 98
    base.RULES = rules
    base.main()

if __name__ == "__main__":
    main()
