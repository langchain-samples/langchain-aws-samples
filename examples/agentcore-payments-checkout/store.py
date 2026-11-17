"""The store: catalog and pricing.

This is the merchant's side of the example. The agent can read the catalog, but every
amount a buyer is charged comes from `price_cart`, never from the model.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

CATALOG: dict[str, dict[str, str]] = {
    "TSHIRT": {
        "name": "LangChain T-shirt",
        "price": "25.00",
        "description": "Soft cotton tee with the LangChain logo.",
    },
    "HOODIE": {
        "name": "LangGraph hoodie",
        "price": "55.00",
        "description": "Heavyweight hoodie for long debugging sessions.",
    },
    "STICKERS": {
        "name": "Sticker pack",
        "price": "5.00",
        "description": "Six vinyl stickers: parrots, chains, and graphs.",
    },
}
CURRENCY = "USD"


def list_catalog() -> list[dict[str, str]]:
    """Return the products the agent may offer."""
    return [
        {"sku": sku, **product, "currency": CURRENCY}
        for sku, product in CATALOG.items()
    ]


def price_cart(items: list[Any]) -> dict[str, Any]:
    """Price a cart. Passed to the checkout middleware as `price_resolver`.

    `items` are the SKUs and quantities the model asked for. Raising rejects the cart,
    and the error message goes back to the model so it can correct itself.

    The middleware calls this once per checkout.

    Each line's `amount` is the price of ONE unit. AgentCore rejects the checkout unless
    `totalAmount` equals the sum of amount x quantity over the lines (plus shipping and
    tax, minus discount, if you send an `amountBreakdown`).
    """
    lines = []
    total = Decimal("0")
    for item in items:
        product = CATALOG.get(item.sku)
        if product is None:
            known = ", ".join(sorted(CATALOG))
            raise ValueError(f"unknown SKU {item.sku!r}. Valid SKUs: {known}")
        unit_price = Decimal(product["price"])
        total += unit_price * item.quantity
        lines.append(
            {
                "sku": item.sku,
                "quantity": item.quantity,
                "amount": {"value": f"{unit_price:.2f}", "currency": CURRENCY},
            }
        )
    return {
        "lineItems": lines,
        "totalAmount": {"value": f"{total:.2f}", "currency": CURRENCY},
    }
