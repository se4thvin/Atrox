"""Conservative token estimates for tool output.

The harness has no tokenizer for a local model, so the tier-0 output cap works on
an estimate: ``atrox.providers.estimate_output_tokens``, which is made to
over-count log-like text (digits, digests, punctuation) rather than under-count
it. The estimator lives in ``atrox.providers.tokens`` (its docstring has the
measurements), so that tools which size their own results to the cap, such as
``read``, count exactly as this pipeline does; it is re-exported here.

A tokenizer-backed counter for the active model profile can replace the estimate:
anything that matches :data:`TokenEstimator` can be given to the pipeline.
"""

from collections.abc import Callable

from atrox.providers import estimate_output_tokens, lexical_token_count

__all__ = ["TokenEstimator", "estimate_output_tokens", "lexical_token_count"]

TokenEstimator = Callable[[str], int]
"""A function that returns the (estimated) number of tokens of a text."""
