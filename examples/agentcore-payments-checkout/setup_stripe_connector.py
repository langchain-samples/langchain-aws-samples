"""One-time AWS setup for the checkout example. Safe to re-run.

Creates, in order:
  1. An IAM role the payment manager uses to read your Stripe key
  2. A Stripe payment credential provider that points at your Secrets Manager secret
     and holds your Stripe publishable key (the public key Stripe.js uses in browsers)
  3. A payment manager
  4. A Stripe payment connector

It then writes the generated IDs to .env. It never reads, prints, or stores the Stripe
key: you put the key in Secrets Manager yourself and pass only the secret's ARN.

    uv run python setup_stripe_connector.py --secret-arn <ARN> --publishable-key <KEY>
    uv run python setup_stripe_connector.py --delete      # cleanup
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv

ENV_PATH = Path(__file__).resolve().parent / ".env"
ROLE_NAME = "AgentCoreCheckoutExampleRole"
POLICY_NAME = "AgentCoreCheckoutExample"
PROVIDER_NAME = "checkout-example-stripe"
MANAGER_NAME = "CheckoutExampleManager"
CONNECTOR_NAME = "CheckoutExampleStripeConnector"
IN_PROGRESS = {"CREATING", "UPDATING", "PROVISIONING"}
GENERATED_KEYS = ["PAYMENT_MANAGER_ARN", "PAYMENT_MANAGER_ID", "PAYMENT_CONNECTOR_ID"]


def write_env(updates: dict[str, str]) -> None:
    """Update KEY=value lines in .env in place, without printing any values."""
    lines = (
        ENV_PATH.read_text(encoding="utf-8").splitlines() if ENV_PATH.exists() else []
    )
    remaining = dict(updates)
    output = []
    for line in lines:
        key = line.split("=", 1)[0].strip()
        if "=" in line and not line.lstrip().startswith("#") and key in remaining:
            output.append(f"{key}={remaining.pop(key)}")
        else:
            output.append(line)
    output.extend(f"{key}={value}" for key, value in remaining.items())
    ENV_PATH.write_text("\n".join(output) + "\n", encoding="utf-8")


def wait_until_ready(fetch, label: str, timeout: int = 300) -> None:
    deadline = time.time() + timeout
    while True:
        status = fetch().get("status")
        print(f"   {label}: {status}")
        if status == "READY":
            return
        if status not in IN_PROGRESS:
            sys.exit(f"{label} stopped in status {status}. Fix that, then re-run.")
        if time.time() > deadline:
            sys.exit(f"Timed out waiting for {label}.")
        time.sleep(5)


def role_documents(account: str, region: str, secret_arn: str) -> tuple[dict, dict]:
    trust = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"Service": "bedrock-agentcore.amazonaws.com"},
                "Action": "sts:AssumeRole",
                "Condition": {"StringEquals": {"aws:SourceAccount": account}},
            }
        ],
    }
    policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": "AgentCorePayments",
                "Effect": "Allow",
                "Action": [
                    "bedrock-agentcore:GetWorkloadAccessToken",
                    "bedrock-agentcore:CreateWorkloadIdentity",
                    "bedrock-agentcore:GetResourcePaymentToken",
                    # Lets the service tag the workload identity when you pass --tag.
                    "bedrock-agentcore:TagResource",
                ],
                "Resource": f"arn:aws:bedrock-agentcore:{region}:{account}:*",
            },
            {
                "Sid": "ReadStripeKey",
                "Effect": "Allow",
                "Action": "secretsmanager:GetSecretValue",
                "Resource": secret_arn,
            },
            {
                "Sid": "StsSetContext",
                "Effect": "Allow",
                "Action": "sts:SetContext",
                "Resource": f"arn:aws:sts::{account}:self",
            },
        ],
    }
    return trust, policy


def create(args: argparse.Namespace, session: boto3.Session, account: str) -> None:
    iam = session.client("iam")
    control = session.client("bedrock-agentcore-control")
    tags = dict(tag.split("=", 1) for tag in args.tag)
    trust, policy = role_documents(account, args.region, args.secret_arn)

    print(f"Account {account}, Region {args.region}")
    if args.dry_run:
        print(f"Would create role {ROLE_NAME}, credential provider {PROVIDER_NAME},")
        print(f"payment manager {MANAGER_NAME}, and Stripe connector {CONNECTOR_NAME}.")
        return

    print("1. IAM role")
    try:
        role_arn = iam.get_role(RoleName=ROLE_NAME)["Role"]["Arn"]
    except iam.exceptions.NoSuchEntityException:
        role_arn = iam.create_role(
            RoleName=ROLE_NAME,
            AssumeRolePolicyDocument=json.dumps(trust),
            Description="AgentCore Payments checkout example: payment manager role",
            Tags=[{"Key": key, "Value": value} for key, value in tags.items()],
        )["Role"]["Arn"]
        time.sleep(10)  # give IAM time to propagate the new role
    iam.put_role_policy(
        RoleName=ROLE_NAME, PolicyName=POLICY_NAME, PolicyDocument=json.dumps(policy)
    )
    time.sleep(10)  # give IAM time to propagate the policy

    print("2. Stripe credential provider")
    stripe_configuration = {
        "restrictedKeySource": "EXTERNAL",
        "restrictedKeyConfig": {
            "secretId": args.secret_arn,
            "jsonKey": "restrictedKey",
        },
        "publishableKey": args.publishable_key,
    }
    providers = {
        p["name"]: p
        for p in control.list_payment_credential_providers().get(
            "credentialProviders", []
        )
    }
    if PROVIDER_NAME in providers:
        provider_arn = providers[PROVIDER_NAME]["credentialProviderArn"]
        control.update_payment_credential_provider(
            name=PROVIDER_NAME,
            credentialProviderVendor="Stripe",
            providerConfigurationInput={"stripeConfiguration": stripe_configuration},
        )
    else:
        provider_arn = control.create_payment_credential_provider(
            name=PROVIDER_NAME,
            credentialProviderVendor="Stripe",
            providerConfigurationInput={"stripeConfiguration": stripe_configuration},
            **({"tags": tags} if tags else {}),
        )["credentialProviderArn"]

    print("3. Payment manager")
    managers = {
        m["name"]: m for m in control.list_payment_managers().get("paymentManagers", [])
    }
    if MANAGER_NAME in managers:
        manager_id = managers[MANAGER_NAME]["paymentManagerId"]
    else:
        manager_id = control.create_payment_manager(
            name=MANAGER_NAME,
            authorizerType="AWS_IAM",
            roleArn=role_arn,
            **({"tags": tags} if tags else {}),
        )["paymentManagerId"]
    wait_until_ready(
        lambda: control.get_payment_manager(paymentManagerId=manager_id),
        "payment manager",
    )
    manager_arn = control.get_payment_manager(paymentManagerId=manager_id)[
        "paymentManagerArn"
    ]

    print("4. Stripe connector")
    connectors = {
        c["name"]: c
        for c in control.list_payment_connectors(paymentManagerId=manager_id).get(
            "paymentConnectors", []
        )
    }
    if CONNECTOR_NAME in connectors:
        connector_id = connectors[CONNECTOR_NAME]["paymentConnectorId"]
    else:
        connector_id = control.create_payment_connector(
            paymentManagerId=manager_id,
            name=CONNECTOR_NAME,
            type="Stripe",
            credentialProviderConfigurations=[
                {"stripe": {"credentialProviderArn": provider_arn}}
            ],
        )["paymentConnectorId"]
    wait_until_ready(
        lambda: control.get_payment_connector(
            paymentManagerId=manager_id, paymentConnectorId=connector_id
        ),
        "connector",
    )

    write_env(
        {
            "AWS_REGION": args.region,
            "PAYMENT_MANAGER_ARN": manager_arn,
            "PAYMENT_MANAGER_ID": manager_id,
            "PAYMENT_CONNECTOR_ID": connector_id,
        }
    )
    print("\nDone. The generated IDs are in .env. Next: README step 5.")


def delete(session: boto3.Session) -> None:
    """Delete what this script created. The Stripe secret is left alone."""
    iam = session.client("iam")
    control = session.client("bedrock-agentcore-control")
    # Look the resources up by name, so a setup that stopped partway can be cleaned up.
    managers = {
        m["name"]: m for m in control.list_payment_managers().get("paymentManagers", [])
    }
    manager_id = managers.get(MANAGER_NAME, {}).get("paymentManagerId")
    connectors = (
        control.list_payment_connectors(paymentManagerId=manager_id).get(
            "paymentConnectors", []
        )
        if manager_id
        else []
    )
    connector_id = next(
        (c["paymentConnectorId"] for c in connectors if c["name"] == CONNECTOR_NAME),
        None,
    )

    def attempt(label: str, call) -> None:
        try:
            call()
            print(f"Deleted {label}")
        except ClientError as error:
            code = error.response["Error"]["Code"]
            if code in ("ResourceNotFoundException", "NoSuchEntity"):
                print(f"Already gone: {label}")
            else:
                sys.exit(
                    f"Could not delete {label}: {code}. Fix that, then re-run --delete."
                )

    if manager_id and connector_id:
        attempt(
            "connector",
            lambda: control.delete_payment_connector(
                paymentManagerId=manager_id, paymentConnectorId=connector_id
            ),
        )
        time.sleep(5)
    if manager_id:
        attempt(
            "payment manager",
            lambda: control.delete_payment_manager(paymentManagerId=manager_id),
        )
    attempt(
        "credential provider",
        lambda: control.delete_payment_credential_provider(name=PROVIDER_NAME),
    )
    attempt(
        "role policy",
        lambda: iam.delete_role_policy(RoleName=ROLE_NAME, PolicyName=POLICY_NAME),
    )
    attempt("role", lambda: iam.delete_role(RoleName=ROLE_NAME))
    write_env({key: "" for key in GENERATED_KEYS})
    print(
        "\nCleared the generated IDs in .env. "
        "Delete the Stripe secret and revoke the Stripe key yourself."
    )


def main() -> None:
    load_dotenv(ENV_PATH)
    parser = argparse.ArgumentParser(
        description="Set up or delete the AWS resources for the checkout example."
    )
    parser.add_argument(
        "--secret-arn",
        help="ARN of the Secrets Manager secret that holds the Stripe restricted key",
    )
    parser.add_argument(
        "--publishable-key",
        help="Stripe test publishable key (pk_test_...). It is public by design",
    )
    parser.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-1"))
    parser.add_argument(
        "--tag",
        action="append",
        default=[],
        help="key=value tag for created resources; repeatable",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Show what would be created, then stop"
    )
    parser.add_argument(
        "--delete", action="store_true", help="Delete the resources this script created"
    )
    args = parser.parse_args()
    if args.delete and args.dry_run:
        parser.error("--dry-run works only without --delete")

    session = boto3.Session(region_name=args.region)
    if args.delete:
        delete(session)
        return
    if not args.secret_arn:
        parser.error("--secret-arn is required (see README step 3)")
    if not args.publishable_key or not re.fullmatch(
        r"pk_test_[A-Za-z0-9]+", args.publishable_key
    ):
        parser.error("--publishable-key is required and must start with pk_test_")
    account = session.client("sts").get_caller_identity()["Account"]
    create(args, session, account)


if __name__ == "__main__":
    main()
