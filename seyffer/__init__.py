# Copyright 2026 The Seyffer Authors
# SPDX-License-Identifier: Apache-2.0
"""Seyffer reference code: search on secret-shared embeddings across independent custodians.

Research prototype. Not audited. Not for production or for real data. See README.md and DESIGN.md.
"""
from .field import PRIME, share, reconstruct
from .search import Params, share_database, share_query, custodian_scores, open_scores, top_k
from .verify import Verifier
from .encode import encode, decode_scores

__version__ = "0.1.0"
__all__ = ["PRIME", "share", "reconstruct", "Params", "share_database", "share_query", "custodian_scores",
           "open_scores", "top_k", "Verifier", "encode", "decode_scores"]
