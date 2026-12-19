"""Keep synthetic offline budget tests within their historical pricing window."""

from datetime import datetime

import pytest

from exp1_prospective.context_reversal import frontier_budget
from exp1_prospective.context_reversal import run_frozen_frontier


@pytest.fixture(autouse=True)
def historical_pricing_clock(request, monkeypatch):
    if request.path.name not in {
        "test_frontier_budget.py",
        "test_frontier_batch.py",
        "test_frontier_token_certificate.py",
    }:
        return

    class FixtureDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromisoformat(frontier_budget.PRICE_VALID_THROUGH).replace(
                tzinfo=tz
            )

    monkeypatch.setattr(run_frozen_frontier, "datetime", FixtureDateTime)
