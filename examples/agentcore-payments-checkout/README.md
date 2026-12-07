# AgentCore Payments checkout with LangChain

Build a LangChain shopping agent that takes a card payment. You chat with the agent, it
starts a checkout, you approve the order and pay with a Stripe test card in your browser,
and the agent confirms the payment.

The [agentcore-payments](../agentcore-payments) example shows an agent that **pays** for a
paid API. This example is the other side: an agent that **sells**.

The agent uses `AgentCorePaymentsCheckoutMiddleware` from the `langchain-aws` package, which
you install with its `payments` extra.
Amazon Bedrock AgentCore Payments talks to Stripe; your backend never sees card numbers or
calls Stripe.

## Will this spend real money?

No. Everything runs in Stripe test mode, where you pay with Stripe's test card and no money
moves. You may still see small AWS charges for Bedrock model calls and for one Secrets
Manager secret.

- Use a Stripe **test** key (`rk_test_...`). Never use a live key with this example.
- Pay only with the test card `4242 4242 4242 4242`.

## What the agent does

1. You ask for products. The agent reads the store's catalog.
2. You say what to buy. The agent calls `create_checkout` with SKUs and quantities.
3. The middleware creates an AgentCore payment intent and pauses the agent.
4. The page shows AgentCore's approval widget, then Stripe's payment form.
5. After you pay, the backend authorizes the payment and resumes the agent. The agent reads
   the result and tells you.

Three things keep this safe, and `verify.py` checks each of them offline:

- **The model never sets a price.** It sends SKUs and quantities; `price_cart` in `store.py`
  sets every amount.
- **The agent never sees payment credentials.** The approval link and Stripe's client secret
  go from the backend straight to your browser.
- **A payment can't be made twice.** When the agent resumes after the pause, the payment that
  was already created is reused, never created again.

The agent also never reports a paid order as unpaid: it reads the payment from AgentCore
instead of trusting the page.

The agent can only create, read, and cancel payments. Starting, authorizing, and capturing a
payment happen in the backend (`app.py` and `capture_payment.py`), as AgentCore Payments
requires. The backend starts a payment only after AgentCore records the buyer's approval.

## Files

| File | What it is |
|---|---|
| `store.py` | The store: catalog and `price_cart` |
| `agent.py` | The agent, the checkout middleware, and the checkout backend. Start reading here |
| `app.py` | Web backend: chat, plus the checkout handoff while the agent is paused |
| `capture_payment.py` | Captures a payment later, as your fulfillment system would |
| `static/` | The chat page, with the approval widget and Stripe payment form |
| `setup_stripe_connector.py` | One-time AWS setup, and cleanup |
| `verify.py` | Offline check. No AWS, model, or Stripe calls |

## Accounts at a glance

| Account | Needed? | What to do |
|---|---|---|
| AWS | Required | Use an account with AgentCore Payments access and Bedrock model access. |
| Stripe | Required | Create a free account and stay in test mode. No business details needed. |
| LangSmith | Optional | Add a key in step 6 to trace the agent. |

## 1. Confirm AWS access

Confirm that the AWS CLI in the terminal you will use can reach AWS:

~~~bash
aws sts get-caller-identity
~~~

Your AWS user or role needs permission to create an IAM role and pass it to AgentCore, a
Secrets Manager secret, and AgentCore Payments resources. The Bedrock model named by
`MODEL_ID` must be available in your Region. See
[Access Amazon Bedrock foundation models](https://docs.aws.amazon.com/bedrock/latest/userguide/model-access.html).

## 2. Install

You need Python 3.11 or newer, [`uv`](https://docs.astral.sh/uv/getting-started/installation/),
and Node.js 18 or newer. From the repository root:

~~~bash
cd examples/agentcore-payments-checkout
cp .env.example .env
~~~

Then install the Python packages:

~~~bash
uv sync --python 3.12
~~~

If you cannot use `uv`, use the fallback requirements:

~~~bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
~~~

The commands below use `uv run`. If you used the fallback, keep the virtual environment
active and remove `uv run` from each command.

## 3. Create a Stripe test key and store it in AWS

1. Create a [Stripe account](https://dashboard.stripe.com/register) and confirm the
   dashboard says **Test mode** or **Sandbox**.
2. Open **Developers → API keys** and click **Create secret key**.
3. Choose **Sharing with a third-party service**. Do not choose **Building your own
   integration**; that creates a full-access key.
4. Enter any vendor name and URL, for example `AWS AgentCore Payments`. They are labels only.
5. Under permissions, click **Edit**. Set **Payment Intents** to **Write** and leave
   everything else as **None**.
6. Create the key. Stripe may email a verification link; open it in the same browser.
7. Copy the key. It starts with `rk_test_` and is shown only once.

Store it in AWS Secrets Manager. This command asks for the key without showing it, so it
stays out of your shell history:

~~~bash
printf 'Stripe restricted key: '; read -rs RK; echo; printf '{"restrictedKey":"%s"}' "$RK" | aws secretsmanager create-secret --name agentcore-checkout-example/stripe --secret-string file:///dev/stdin --query ARN --output text; unset RK
~~~

The command prints the secret's ARN. You need it in the next step. Never put the key itself
in `.env`, a source file, or a chat.

## 4. Create the AgentCore Payments resources

You also need your Stripe **publishable key**. In the Stripe dashboard, open
**Developers → API keys** and copy the key that starts with `pk_test_`. Unlike the restricted
key, it is public by design: Stripe.js uses it in the buyer's browser.

~~~bash
uv run python setup_stripe_connector.py --secret-arn <the ARN from step 3> --publishable-key <pk_test_...> --dry-run
uv run python setup_stripe_connector.py --secret-arn <the ARN from step 3> --publishable-key <pk_test_...>
~~~

The script creates an IAM role, a Stripe credential provider, a payment manager, and a Stripe
payment connector, then writes the payment manager and connector IDs to `.env`. It is safe to
re-run. If your organization requires tags on new resources, add `--tag key=value`
(repeatable).

## 5. Prepare the checkout page

~~~bash
npm install
~~~

`npm install` adds the AgentCore buyer approval browser SDK,
[`@aws/buyer-approval-sdk-agentcore-payments`](https://www.npmjs.com/package/@aws/buyer-approval-sdk-agentcore-payments),
which `app.py` serves to the page.

The example serves the page on `http://localhost:8000`; set `PORT` in `.env` to change the
port. Browsers treat `localhost` as secure, and AgentCore accepts it as the checkout page's
address, so you don't need a certificate. Any other host needs HTTPS, which this example
doesn't set up.

## 6. Optional: trace the agent in LangSmith

Set these in `.env` to see each model call, tool call, and the pause and resume in
[LangSmith](https://aws.smith.langchain.com/):

~~~bash
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://aws.api.smith.langchain.com
LANGSMITH_API_KEY=<your-aws-region-langsmith-api-key>
LANGSMITH_PROJECT=agentcore-payments-checkout
~~~

Traces contain your chat messages and tool results. They don't contain the approval link or
Stripe's client secret, because those never pass through the agent.

## 7. Run the agent

~~~bash
uv run python app.py
~~~

Open <http://localhost:8000>. Then:

1. Ask what the store sells, then ask to buy something, for example "two T-shirts please".
2. Confirm the order when the agent asks. The checkout panel opens below the chat.
3. Approve the order in the AgentCore widget. If the button is greyed out, scroll down inside
   the widget first.
4. Pay with `4242 4242 4242 4242`, any future expiry date, and any CVC.
5. The agent confirms the payment. You can see it in your Stripe test dashboard under
   **Payments**.

Try cancelling a checkout, or asking for a product that doesn't exist, to see how the agent
handles them.

### Authorize now, capture later

Stripe allows this only on accounts with [multicapture](https://docs.stripe.com/payments/multicapture)
enabled, which you request from Stripe. On other accounts, including most test accounts, the
Stripe form rejects the payment with "This account is not eligible for the requested card
features" and nothing is charged.

Set `CAPTURE_STRATEGY=FUTURE` in `.env` and restart. Checkout now places a hold instead of
charging. To capture the payment, for example when the order ships, run this with the
payment intent ID from the `Checkout paused for payment intent` line in the terminal:

~~~bash
uv run python capture_payment.py <payment_intent_id>
~~~

It captures the authorized amount.

## Offline check

This check does not read `.env`, call AWS, invoke a model, or contact Stripe:

~~~bash
uv run python verify.py
~~~

## 8. Cleanup

~~~bash
uv run python setup_stripe_connector.py --delete
~~~

This deletes the connector, payment manager, credential provider, and IAM role, and clears
the generated IDs in `.env`. Then:

1. Delete the secret: `aws secretsmanager delete-secret --secret-id agentcore-checkout-example/stripe --force-delete-without-recovery`
2. In Stripe, open **Developers → API keys** and delete the restricted key.

## Troubleshooting

- **`Missing PAYMENT_MANAGER_ARN`:** run step 4.
- **Setup says access denied:** confirm your AWS permissions and Region. If your organization
  enforces tags, pass `--tag`.
- **The approval widget doesn't load:** open the page at `http://localhost:8000` (or your
  `PORT`), not `127.0.0.1` or another host name.
- **"AgentCore returned no Stripe publishable key":** re-run step 4 with `--publishable-key`.
- **The page says the checkout can't continue:** the buyer's approval may have expired; an
  approval lasts 15 minutes. Cancel the checkout and start a new one.
- **The page says AgentCore has no record of your approval:** the backend checks the approval
  before it starts the payment, and AgentCore didn't show it as confirmed. Cancel the checkout
  and start a new one.
- **The agent says checkout could not be started:** check the terminal running `app.py` for
  the reason. A common one: each line item's `amount` must be the price of one unit, and the
  total must equal the sum of amount × quantity.
- **The card is declined:** use the test card above, and check that the Stripe key is a test
  key from the same Stripe account you are viewing.
- **The model call fails:** confirm Bedrock access to `MODEL_ID` in `AWS_REGION`.

## Before using this in production

- Replace the in-memory checkpointer and the `pending` dictionary in `app.py` with durable
  storage, so a paused checkout survives a restart.
- Create the middleware, backend, and agent per signed-in buyer, with that buyer's ID as
  `user_id`, instead of one shared `BUYER_ID`.
- Keep `price_cart` as the only source of amounts.
- Give the agent and the backend separate IAM roles: pass `boto3_session=` to
  `AgentCorePaymentsCheckoutMiddleware` and `AgentCorePaymentsCheckoutBackend` in `agent.py`.
  The agent's role only needs to create, read, and cancel payment intents and create approval
  links. The backend's role needs to read, initiate, authorize, and capture payment intents: it
  reads a payment intent before it starts or captures the payment.
- Capture from your real fulfillment system, only for orders that have shipped.
- Serve the page from your real HTTPS origin and keep the Content-Security-Policy in `app.py`.
- Find paid orders whose agent was never resumed. AgentCore records a Stripe payment only when
  the payment intent is authorized, so such an order can stay `INITIATED`. Soon after the buyer
  pays, call `AgentCorePaymentsCheckoutBackend.authorize_payment_intent` on it (for Stripe that
  verifies the payment without charging again). If it raises `PaymentError`, check the payment
  in Stripe.
- Never log the approval link or the payment provider's data.
