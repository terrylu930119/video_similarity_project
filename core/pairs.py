"""Deterministic pair ordering shared by workers and the CLI."""
from itertools import combinations


def pair_ids(ids, reference=None):
    unique = dict.fromkeys(ids)
    if reference is None:
        yield from combinations(unique, 2)
    elif reference in unique:
        for target in unique:
            if target != reference:
                yield reference, target
