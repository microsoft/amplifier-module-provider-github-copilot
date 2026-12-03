"""Running USD cost total for the kernel ``session.cost`` channel.

Contract: observability:Cost:MUST:1,2,3
"""

from __future__ import annotations

from decimal import Decimal


class SessionCost:
    """Accumulates per-call costs for one mounted provider.

    A call with unknown cost (``None``) makes the total unknown rather than
    zero: ``None`` never means free. The known subtotal is kept private, since
    it is not a complete session cost.
    """

    def __init__(self) -> None:
        self._total = Decimal(0)
        self._has_data = False
        self._unknown = False

    def add(self, cost: Decimal | None) -> None:
        """Record the cost of one completed call."""
        self._has_data = True
        if cost is None:
            self._unknown = True
        else:
            self._total += cost

    def total(self) -> Decimal | None:
        """Return the exact total, or ``None`` when unknown or nothing was added."""
        if not self._has_data or self._unknown:
            return None
        return self._total

    def contribution(self) -> dict[str, str | None] | None:
        """Return the ``session.cost`` contribution, or ``None`` before any call.

        ``cost_usd`` is a string so the payload stays exact across JSON boundaries.
        """
        if not self._has_data:
            return None
        return {"cost_usd": None if self._unknown else str(self._total)}
