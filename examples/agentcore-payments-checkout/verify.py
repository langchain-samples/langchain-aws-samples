"""Offline verification for the AgentCore Payments checkout example.

This script does not read .env, call AWS, invoke a model, or contact Stripe. It runs the
real agent, middleware, and web backend against a fake AgentCore client and a scripted
model, and checks the properties the example depends on:

- the model can send only SKUs and quantities, and the store sets the amount
- checkout pauses the agent, and the pause carries no credentials
- the approval URL and the provider's payment data reach the browser but never the agent
- the backend starts a payment only after AgentCore records the buyer's approval
- the backend authorizes a paid checkout once; the agent only reads the result
- any other result cancels the payment
- resuming cannot create or authorize a second payment

    uv run python verify.py
"""

from __future__ import annotations

import json
import os
from decimal import Decimal
from typing import Any
from unittest.mock import MagicMock, patch

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from starlette.testclient import TestClient

from agent import Settings
from app import create_app
from store import CATALOG, price_cart

# Keep this check offline even if the shell has LangSmith tracing turned on.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

INTENT_ID = "payment-intent-Ab3Xy9Kd2Mn7Qp4"
APPROVAL_URL = "https://bedrock-agentcore.us-east-1.amazonaws.com/approval/URL-SENTINEL"
CLIENT_SECRET = "pi_123_secret_CLIENT-SECRET-SENTINEL"
SETTINGS = Settings(
    payment_manager_arn=(
        "arn:aws:bedrock-agentcore:us-east-1:123456789012:payment-manager/"
        "example-a1b2c3d4e5"
    ),
    payment_connector_id="stripe-connector-9z8y7x6w5v",
)


class ScriptedModel(BaseChatModel):
    """Plays back a fixed list of AI messages. Stands in for the Bedrock model."""

    responses: list
    index: int = 0

    @property
    def _llm_type(self) -> str:
        return "offline-verification-script"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedModel":
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        message = self.responses[min(self.index, len(self.responses) - 1)]
        self.index += 1
        return ChatResult(generations=[ChatGeneration(message=message)])


def intent(
    status: str, approval: str = "BUYER_APPROVAL_CONFIRMED", details: dict | None = None
) -> dict:
    return {
        "paymentIntentId": INTENT_ID,
        "status": status,
        "buyerApprovalStatus": approval,
        "captureStrategy": "INSTANT",
        "checkoutDetails": details
        or {"totalAmount": {"value": "55.00", "currency": "USD"}},
    }


def fake_agentcore_client() -> MagicMock:
    """A stand-in for the boto3 bedrock-agentcore client."""
    client = MagicMock()
    client.create_payment_intent.side_effect = lambda **kw: {
        "paymentIntent": intent(
            "CREATED", "BUYER_APPROVAL_REQUIRED", kw["checkoutDetails"]
        )
    }
    client.create_buyer_approval_url.return_value = {
        "buyerApprovalUrl": APPROVAL_URL,
        "expiresAt": "soon",
    }
    client.initiate_payment_intent.return_value = {
        "partnerIntentData": {
            "clientSecret": CLIENT_SECRET,
            "publishableKey": "pk_test_example",
        }
    }

    def authorize(**kwargs: Any) -> dict:
        # AgentCore records the payment, so later reads show it as captured.
        client.get_payment_intent.return_value = {"paymentIntent": intent("CAPTURED")}
        return {
            "paymentIntent": intent("CAPTURED"),
            "capture": {"captureId": "capture-Cq8Rt2Vw5Yz1Bd6", "status": "CAPTURED"},
        }

    client.authorize_payment_intent.side_effect = authorize
    client.get_payment_intent.return_value = {
        "paymentIntent": intent("CREATED", "BUYER_APPROVAL_REQUIRED")
    }
    client.cancel_payment_intent.return_value = {
        "paymentIntent": intent("CANCELLED", "BUYER_APPROVAL_REQUIRED")
    }
    return client


def buyer_approves(client: MagicMock) -> None:
    """Stand in for the buyer approving the order in the AgentCore widget."""
    client.get_payment_intent.return_value = {
        "paymentIntent": intent("CREATED", "BUYER_APPROVAL_CONFIRMED")
    }


def checkout_call(items: list[dict]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "create_checkout", "args": {"items": items}, "id": "call_1"}
        ],
    )


def new_app(responses: list) -> tuple[TestClient, MagicMock, Any]:
    client = fake_agentcore_client()
    with patch("bedrock_agentcore.payments.manager.boto3.Session") as session_cls:
        session = MagicMock()
        session.region_name = SETTINGS.region
        session.client.return_value = client
        session_cls.return_value = session
        app = create_app(SETTINGS, ScriptedModel(responses=responses))
    return TestClient(app), client, app


def post(http: TestClient, path: str, body: dict, expected: int = 200) -> dict:
    response = http.post(path, json=body)
    assert response.status_code == expected, (
        f"{path}: expected {expected}, got {response.status_code} {response.text}"
    )
    return response.json()


def verify_pricing() -> None:
    cart = [
        type("Item", (), {"sku": "TSHIRT", "quantity": 2})(),
        type("Item", (), {"sku": "STICKERS", "quantity": 1})(),
    ]
    priced = price_cart(cart)
    assert priced["totalAmount"] == {"value": "55.00", "currency": "USD"}, priced
    # AgentCore's rule: a line's amount is a unit price, and the total is the sum of
    # amount x quantity.
    assert [line["amount"]["value"] for line in priced["lineItems"]] == [
        "25.00",
        "5.00",
    ], priced
    recomputed = sum(
        Decimal(line["amount"]["value"]) * line["quantity"]
        for line in priced["lineItems"]
    )
    assert recomputed == Decimal(priced["totalAmount"]["value"]), priced
    try:
        price_cart([type("Item", (), {"sku": "NOT-A-SKU", "quantity": 1})()])
    except ValueError:
        pass
    else:
        raise AssertionError("price_cart must reject unknown SKUs")
    print("ok  the store prices carts and rejects unknown SKUs")


def verify_completed_checkout() -> None:
    cart = [{"sku": "TSHIRT", "quantity": 2}, {"sku": "STICKERS", "quantity": 1}]
    http, client, _ = new_app(
        [checkout_call(cart), AIMessage(content="Your order is paid.")]
    )

    paused = post(http, "/api/chat", {"message": "two shirts and stickers please"})
    assert paused["type"] == "checkout", paused
    thread_id = paused["thread_id"]
    request = paused["checkout"]
    assert request["payment_intent_id"] == INTENT_ID
    assert request["total_amount"] == {"value": "55.00", "currency": "USD"}
    sent = client.create_payment_intent.call_args.kwargs
    assert sent["checkoutDetails"]["totalAmount"]["value"] == "55.00"
    assert sent["userId"] == SETTINGS.buyer_id
    print("ok  checkout pauses the agent with the store's total")

    serialized = json.dumps(paused)
    assert "SENTINEL" not in serialized and "secret" not in serialized.lower()
    client.authorize_payment_intent.assert_not_called()
    print("ok  the pause carries no credentials, and nothing is authorized yet")

    post(http, "/api/chat", {"thread_id": thread_id, "message": "hello?"}, expected=409)
    print("ok  chat is blocked while a checkout is open")

    assert (
        post(http, "/api/checkout/approval-url", {"thread_id": thread_id})[
            "buyerApprovalUrl"
        ]
        == APPROVAL_URL
    )
    refused = post(
        http, "/api/checkout/initiate", {"thread_id": thread_id}, expected=400
    )
    assert "approval" in refused["error"], refused
    client.initiate_payment_intent.assert_not_called()
    print("ok  the payment can't start before the buyer approves")

    buyer_approves(client)
    data = post(http, "/api/checkout/initiate", {"thread_id": thread_id})[
        "partnerIntentData"
    ]
    assert data["clientSecret"] == CLIENT_SECRET
    assert (
        client.create_buyer_approval_url.call_args.kwargs["parentOrigin"]
        == SETTINGS.checkout_origin
    )
    print("ok  the backend hands the approval URL and payment data to the browser")

    done = post(
        http, "/api/checkout/complete", {"thread_id": thread_id, "status": "completed"}
    )
    assert done == {
        "thread_id": thread_id,
        "type": "message",
        "text": "Your order is paid.",
    }, done
    assert client.authorize_payment_intent.call_count == 1
    assert client.create_payment_intent.call_count == 1, (
        "resume must not create a second payment intent"
    )
    print("ok  the backend authorizes once, and resuming creates no second payment")

    post(
        http,
        "/api/checkout/complete",
        {"thread_id": thread_id, "status": "completed"},
        expected=404,
    )
    assert client.authorize_payment_intent.call_count == 1
    print("ok  a repeated resume is rejected and does not authorize again")


def verify_agent_never_sees_credentials() -> None:
    http, client, app = new_app(
        [checkout_call([{"sku": "HOODIE", "quantity": 1}]), AIMessage(content="Done.")]
    )
    thread_id = post(http, "/api/chat", {"message": "a hoodie"})["thread_id"]
    post(http, "/api/checkout/approval-url", {"thread_id": thread_id})
    buyer_approves(client)
    post(http, "/api/checkout/initiate", {"thread_id": thread_id})
    post(
        http, "/api/checkout/complete", {"thread_id": thread_id, "status": "completed"}
    )

    state = app.state.agent.get_state({"configurable": {"thread_id": thread_id}})
    transcript = json.dumps(
        [message.model_dump() for message in state.values["messages"]], default=str
    )
    assert "SENTINEL" not in transcript, "a credential reached the agent's messages"
    tool_message = next(
        m for m in state.values["messages"] if isinstance(m, ToolMessage)
    )
    result = json.loads(tool_message.content)
    assert result["outcome"] == "completed" and result["status"] == "CAPTURED", result
    print("ok  the approval URL and client secret never reach the agent's messages")


def verify_cancelled_checkout() -> None:
    http, client, _ = new_app(
        [
            checkout_call([{"sku": "STICKERS", "quantity": 1}]),
            AIMessage(content="No charge was made."),
        ]
    )
    thread_id = post(http, "/api/chat", {"message": "stickers"})["thread_id"]
    done = post(
        http, "/api/checkout/complete", {"thread_id": thread_id, "status": "cancelled"}
    )
    assert done["type"] == "message"
    client.authorize_payment_intent.assert_not_called()
    client.cancel_payment_intent.assert_called_once()
    print("ok  a cancelled checkout is cancelled with AgentCore and never authorized")


def verify_model_cannot_set_price() -> None:
    cheap = [
        {
            "sku": "HOODIE",
            "quantity": 1,
            "price": "0.01",
            "amount": {"value": "0.01", "currency": "USD"},
        }
    ]
    http, client, _ = new_app([checkout_call(cheap), AIMessage(content="ok")])
    paused = post(http, "/api/chat", {"message": "hoodie for a cent"})
    assert paused["type"] == "checkout"
    assert paused["checkout"]["total_amount"]["value"] == CATALOG["HOODIE"]["price"]
    assert (
        client.create_payment_intent.call_args.kwargs["checkoutDetails"]["totalAmount"][
            "value"
        ]
        == "55.00"
    )
    print("ok  a price supplied by the model is ignored")

    http, client, _ = new_app(
        [
            checkout_call([{"sku": "FREE-LAPTOP", "quantity": 1}]),
            AIMessage(content="Sorry."),
        ]
    )
    reply = post(http, "/api/chat", {"message": "free laptop"})
    assert reply["type"] == "message"
    client.create_payment_intent.assert_not_called()
    print("ok  an unknown SKU never reaches AgentCore")


def main() -> None:
    verify_pricing()
    verify_completed_checkout()
    verify_agent_never_sees_credentials()
    verify_cancelled_checkout()
    verify_model_cannot_set_price()
    print("\nAll offline checks passed.")


if __name__ == "__main__":
    main()
