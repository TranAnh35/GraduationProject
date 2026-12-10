"""Causal knowledge graph of the 2026 experiment series (archived research log).

This package is **not** part of the `src` pipeline package.  It records why earlier
directions and mechanisms were accepted, rejected or abandoned, and it is kept so the
decisions remain traceable.  Run it manually from the repo root:

    python -m knowledge.build --db knowledge/graph.sqlite
    python -m knowledge.queries ALL

`graph.sqlite` is a generated artifact and is git-ignored.
"""
