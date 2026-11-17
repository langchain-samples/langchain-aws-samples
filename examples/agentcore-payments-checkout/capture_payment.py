"""Capture the payment for a FUTURE checkout, for example when the order ships.

    uv run python capture_payment.py <payment_intent_id>

This stands in for your fulfillment system. It runs in your backend, not in the
agent: AgentCore Payments lets only the backend capture. It captures the authorized
amount. Retrying while a capture is pending reuses its idempotency token, so it
doesn't capture twice.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from bedrock_agentcore.payments import PaymentError
from dotenv import load_dotenv

from agent import Settings, build_checkout_backend


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("payment_intent_id", help="The payment intent to capture")
    args = parser.parse_args()

    load_dotenv(Path(__file__).resolve().parent / ".env")
    backend = build_checkout_backend(Settings.from_env())
    try:
        result = backend.capture_payment_intent(args.payment_intent_id)
    except PaymentError as exc:
        raise SystemExit(f"The capture failed ({exc.code}): {exc}") from None

    capture = result["capture"]
    print(
        f"Capture {capture['captureId']}: {capture['status']}. "
        f"Payment intent: {result['paymentIntent']['status']}."
    )
    if capture["status"] == "CAPTURE_PENDING":
        print("The capture is pending. Run this again later to check it.")


if __name__ == "__main__":
    main()
