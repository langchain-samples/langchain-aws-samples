"""The shopping agent: a LangChain agent with AgentCore Payments checkout middleware."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from bedrock_agentcore.payments.integrations.langgraph import (
    AgentCorePaymentsCheckoutBackend,
    AgentCorePaymentsCheckoutConfig,
    AgentCorePaymentsCheckoutMiddleware,
)
from langchain.agents import create_agent
from langchain.tools import tool

from store import list_catalog, price_cart

SYSTEM_PROMPT = """You are the shopping assistant for {merchant_name}.

Help the buyer choose products and check out.
- Use list_products to see what the store sells. Only offer products from that list.
- Before checking out, confirm the items and quantities with the buyer.
- To take payment, call create_checkout with SKUs and quantities. You never set prices
  or totals; the store does. The buyer approves the order and pays in a secure form on
  the page, so never ask for card details in chat.
- After checkout, tell the buyer plainly what happened, using the outcome, status, and
  amounts the tool returned. Only "completed" means the buyer paid. If the outcome is
  "unknown", say the payment could not be confirmed, that they may have been charged,
  and that the store will check it. Do not start another checkout for that order. For
  any other outcome, say the payment did not go through.
- Use get_payment_intent if the buyer asks about a payment.
- Write plain text without Markdown. The chat page shows your text exactly as written.
"""


@dataclass
class Settings:
    """Everything the example reads from the environment."""

    payment_manager_arn: str
    payment_connector_id: str
    region: str = "us-east-1"
    model_id: str = "us.anthropic.claude-sonnet-4-6"
    merchant_name: str = "LangChain Merch Store"
    merchant_website: str | None = "https://www.langchain.com"
    buyer_id: str = "test-buyer-001"
    capture_strategy: str = "INSTANT"
    port: int = 8000

    @property
    def checkout_origin(self) -> str:
        """The page's origin, which must match the address in the buyer's browser."""
        return f"http://localhost:{self.port}"

    @classmethod
    def from_env(cls) -> "Settings":
        missing = [
            name
            for name in ("PAYMENT_MANAGER_ARN", "PAYMENT_CONNECTOR_ID")
            if not os.environ.get(name)
        ]
        if missing:
            raise SystemExit(
                f"Missing {', '.join(missing)} in .env. "
                "Run setup_stripe_connector.py first (README step 4)."
            )
        return cls(
            payment_manager_arn=os.environ["PAYMENT_MANAGER_ARN"],
            payment_connector_id=os.environ["PAYMENT_CONNECTOR_ID"],
            region=os.environ.get("AWS_REGION", cls.region),
            model_id=os.environ.get("MODEL_ID", cls.model_id),
            merchant_name=os.environ.get("MERCHANT_NAME", cls.merchant_name),
            merchant_website=os.environ.get("MERCHANT_WEBSITE", cls.merchant_website)
            or None,
            buyer_id=os.environ.get("BUYER_ID", cls.buyer_id),
            capture_strategy=os.environ.get(
                "CAPTURE_STRATEGY", cls.capture_strategy
            ).upper(),
            port=int(os.environ.get("PORT", cls.port)),
        )


@tool
def list_products() -> list[dict[str, str]]:
    """List the products the store sells, with SKU, name, description, and price."""
    return list_catalog()


def checkout_config(settings: Settings) -> AgentCorePaymentsCheckoutConfig:
    """The checkout configuration, shared by the middleware and the backend."""
    return AgentCorePaymentsCheckoutConfig(
        payment_manager_arn=settings.payment_manager_arn,
        payment_connector_id=settings.payment_connector_id,
        region=settings.region,
        merchant_name=settings.merchant_name,
        merchant_website=settings.merchant_website,
        price_resolver=price_cart,  # the only source of amounts
        capture_strategy=settings.capture_strategy,
        user_id=settings.buyer_id,  # the model can't change the buyer
        agent_name="langchain-checkout-example",
    )


def build_checkout_middleware(
    settings: Settings,
) -> AgentCorePaymentsCheckoutMiddleware:
    """Create the checkout middleware. This is the core integration.

    Its tools only create, read, and cancel payments. In production, pass
    boto3_session= for an agent IAM role that can do nothing else.
    """
    return AgentCorePaymentsCheckoutMiddleware(checkout_config(settings))


def build_checkout_backend(settings: Settings) -> AgentCorePaymentsCheckoutBackend:
    """Create the backend helper that starts, authorizes, and captures payments.

    Only your backend calls it, never the agent. In production, pass boto3_session=
    for a separate backend IAM role.
    """
    return AgentCorePaymentsCheckoutBackend(checkout_config(settings))


def build_agent(
    model: Any,
    checkout: AgentCorePaymentsCheckoutMiddleware,
    checkpointer: Any,
    merchant_name: str,
):
    """Create the agent. A checkpointer is required because checkout pauses the run."""
    return create_agent(
        model=model,
        tools=[
            list_products
        ],  # the middleware adds create_checkout and get_payment_intent
        middleware=[checkout],
        checkpointer=checkpointer,
        system_prompt=SYSTEM_PROMPT.format(merchant_name=merchant_name),
    )
