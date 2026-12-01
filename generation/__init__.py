"""
Nyaya - generation stage.

Takes the labelled final context set produced by retrieval.orchestrator.retrieve()
and asks a chat model for a grounded answer, then runs deterministic checks on
the answer against the context it was given.

Modules
  prompt.py    - turns the context set into numbered passages and the prompt text
  checks.py    - grounding checks: citations, numbers, section references, abstention
  generate.py  - generate(query, context_set, llm) -> result dict (no network of its own)
  cli.py       - retrieve + generate for one query; writes generation_runs/<qid>.json
"""
