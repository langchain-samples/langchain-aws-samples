"""Web app for the checkout example: chat with the agent, then approve and pay.

    uv run python app.py

The backend has two jobs:
1. Relay chat messages to the agent.
2. Run the checkout handoff while the agent is paused: fetch the buyer approval URL
   from the middleware and the payment provider's browser data from the checkout
   backend, pass them to the buyer's browser, authorize the payment when the buyer
   has paid, and resume the agent.

The approval URL and provider data are credentials. They go to the browser only, and
are never logged, stored, or added to the agent's messages.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any

from bedrock_agentcore.payments import PaymentError
from langchain_aws.middleware import CHECKOUT_INTERRUPT_TYPE
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from agent import (
    Settings,
    build_agent,
    build_checkout_backend,
    build_checkout_middleware,
)
from store import list_catalog

APP_DIR = Path(__file__).resolve().parent
WIDGET_DIR = (
    APP_DIR / "node_modules" / "@aws" / "buyer-approval-sdk-agentcore-payments" / "dist"
)
log = logging.getLogger("checkout-example")


def create_app(settings: Settings, model: Any) -> Starlette:
    """Build the web app around one agent, its checkout middleware, and the backend."""
    checkout = build_checkout_middleware(settings)
    backend = build_checkout_backend(settings)  # starts and authorizes payments
    agent = build_agent(model, checkout, InMemorySaver(), settings.merchant_name)
    pending: dict[str, str] = {}  # thread_id -> payment intent ID of a paused checkout

    def thread_config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}

    def payment_error(step: str, exc: PaymentError) -> JSONResponse:
        """Log the service's error, and return a message for the page."""
        log.warning("%s failed (%s): %s", step, exc.code, exc)
        if exc.code == "BuyerApprovalNotConfirmed":
            message = (
                "AgentCore has no record of your approval, so the payment wasn't "
                "started. Cancel this checkout and start a new one."
            )
        elif exc.code == "ConflictException":
            message = (
                "This checkout can't continue. The approval may have expired: "
                "cancel this checkout and start a new one."
            )
        else:
            message = (
                "The payment service returned an error. See the terminal for details."
            )
        return JSONResponse({"error": message}, status_code=400)

    def respond(thread_id: str, result: dict) -> JSONResponse:
        """Turn an agent result into either a checkout request or a chat reply."""
        interrupts = result.get("__interrupt__") or []
        request = interrupts[0].value if interrupts else None
        if isinstance(request, dict) and request.get("type") == CHECKOUT_INTERRUPT_TYPE:
            pending[thread_id] = request["payment_intent_id"]
            log.info(
                "Checkout paused for payment intent %s", request["payment_intent_id"]
            )
            return JSONResponse(
                {"thread_id": thread_id, "type": "checkout", "checkout": request}
            )
        pending.pop(thread_id, None)
        return JSONResponse(
            {
                "thread_id": thread_id,
                "type": "message",
                "text": result["messages"][-1].text,
            }
        )

    async def index(request: Request) -> FileResponse:
        response = FileResponse(APP_DIR / "static" / "index.html")
        # Allow only what the page needs: the AgentCore approval widget and Stripe.
        response.headers["Content-Security-Policy"] = "; ".join(
            [
                "default-src 'self'",
                "script-src 'self' https://js.stripe.com https://*.js.stripe.com",
                f"frame-src https://bedrock-agentcore.{settings.region}.amazonaws.com "
                "https://js.stripe.com https://*.js.stripe.com "
                "https://hooks.stripe.com",
                "connect-src 'self' https://api.stripe.com https://*.stripe.com",
                "img-src 'self' data: https://*.stripe.com",
                "style-src 'self' 'unsafe-inline'",
                "frame-ancestors 'none'",
                "base-uri 'none'",
            ]
        )
        return response

    async def store_info(request: Request) -> JSONResponse:
        return JSONResponse(
            {"merchant": settings.merchant_name, "catalog": list_catalog()}
        )

    async def chat(request: Request) -> JSONResponse:
        body = await request.json()
        thread_id = body.get("thread_id") or str(uuid.uuid4())
        if thread_id in pending:
            return JSONResponse(
                {"error": "Finish or cancel the open checkout first."}, status_code=409
            )
        message = {"role": "user", "content": str(body["message"])[:2000]}
        try:
            result = await run_in_threadpool(
                agent.invoke, {"messages": [message]}, thread_config(thread_id)
            )
        except Exception:
            log.exception("The agent failed")
            return JSONResponse(
                {"error": "The agent could not reply. See the terminal for details."},
                status_code=502,
            )
        return respond(thread_id, result)

    async def approval_url(request: Request) -> JSONResponse:
        """Checkout step 1: the URL for the AgentCore buyer approval widget."""
        thread_id = (await request.json())["thread_id"]
        if thread_id not in pending:
            return JSONResponse({"error": "No open checkout."}, status_code=404)
        try:
            approval = await run_in_threadpool(
                checkout.create_buyer_approval_url,
                pending[thread_id],
                settings.checkout_origin,
            )
        except PaymentError as exc:
            return payment_error("Creating the approval URL", exc)
        return JSONResponse({"buyerApprovalUrl": approval["buyerApprovalUrl"]})

    async def initiate(request: Request) -> JSONResponse:
        """Checkout step 2: the provider's browser data, after the buyer approves."""
        thread_id = (await request.json())["thread_id"]
        if thread_id not in pending:
            return JSONResponse({"error": "No open checkout."}, status_code=404)
        try:
            payment = await run_in_threadpool(
                backend.initiate_payment_intent, pending[thread_id]
            )
        except PaymentError as exc:
            return payment_error("Starting the payment", exc)
        return JSONResponse({"partnerIntentData": payment["partnerIntentData"]})

    async def complete(request: Request) -> JSONResponse:
        """Checkout step 3: record the payment, then resume the agent."""
        body = await request.json()
        thread_id, status = body["thread_id"], body.get("status")
        # Remove it from `pending` first, so a second click can't resume twice.
        payment_intent_id = pending.pop(thread_id, None)
        if payment_intent_id is None:
            return JSONResponse({"error": "No open checkout."}, status_code=404)
        if status == "completed":
            # AgentCore records the payment only when it is authorized, and verifies it
            # with Stripe. The agent then reads the result; it never authorizes itself.
            try:
                await run_in_threadpool(
                    backend.authorize_payment_intent, payment_intent_id
                )
            except Exception:
                # The agent will report the payment as unconfirmed.
                log.exception("Authorizing the payment failed")
        try:
            result = await run_in_threadpool(
                agent.invoke,
                Command(
                    resume={"status": status, "payment_intent_id": payment_intent_id}
                ),
                thread_config(thread_id),
            )
        except Exception:
            pending[thread_id] = payment_intent_id  # the page can try again
            log.exception("Resuming the agent failed")
            return JSONResponse(
                {"error": "The agent could not finish. Try again."}, status_code=502
            )
        log.info("Checkout resumed with status %s", status)
        return respond(thread_id, result)

    routes = [
        Route("/", index),
        Route("/api/store", store_info),
        Route("/api/chat", chat, methods=["POST"]),
        Route("/api/checkout/approval-url", approval_url, methods=["POST"]),
        Route("/api/checkout/initiate", initiate, methods=["POST"]),
        Route("/api/checkout/complete", complete, methods=["POST"]),
        Mount("/static", StaticFiles(directory=APP_DIR / "static")),
    ]
    if WIDGET_DIR.is_dir():  # absent when verify.py runs without npm install
        routes.append(
            Mount("/vendor/buyer-approval", StaticFiles(directory=WIDGET_DIR))
        )
    app = Starlette(routes=routes)
    app.state.agent = agent  # verify.py reads the agent's state
    return app


def main() -> None:
    import uvicorn
    from dotenv import load_dotenv
    from langchain_aws import ChatBedrockConverse

    load_dotenv(APP_DIR / ".env")
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    settings = Settings.from_env()

    if not WIDGET_DIR.is_dir():
        raise SystemExit(
            "The buyer approval SDK isn't installed. "
            "Run `npm install` first (README step 5)."
        )

    model = ChatBedrockConverse(
        model=settings.model_id, region_name=settings.region, temperature=0
    )
    print(
        f"\n  Open {settings.checkout_origin}  (capture: {settings.capture_strategy})\n"
    )
    uvicorn.run(
        create_app(settings, model),
        host="localhost",
        port=settings.port,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
