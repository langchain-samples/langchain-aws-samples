// Chat with the agent, then run the checkout handoff when the agent pauses.
// The buyer approval URL and Stripe client secret are used here and never logged or stored.
import { captureBuyerApproval, BuyerApprovalError } from "/vendor/buyer-approval/index.js";

const $ = (id) => document.getElementById(id);
let threadId = null;
let stripe = null;
let elements = null;
let approvalController = null;
let lastStatus = null;

async function api(path, body) {
  const response = await fetch(path, {
    method: body ? "POST" : "GET",
    headers: { "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error ?? "Request failed");
  return data;
}

function addMessage(role, text) {
  const el = document.createElement("div");
  el.className = `message ${role}`;
  el.textContent = text;
  $("messages").append(el);
  el.scrollIntoView({ block: "end" });
}

function setChatEnabled(enabled) {
  $("chat-input").disabled = !enabled;
  $("send-btn").disabled = !enabled;
}

function showCheckoutError(text) {
  $("checkout-error").textContent = text;
  $("checkout-error").hidden = false;
}

// Every agent response is either a chat reply or a request to check out.
async function handle(response) {
  threadId = response.thread_id;
  if (response.type === "checkout") {
    await startCheckout(response.checkout);
  } else {
    addMessage("agent", response.text);
    setChatEnabled(true);
    $("chat-input").focus();
  }
}

async function sendMessage(event) {
  event.preventDefault();
  const text = $("chat-input").value.trim();
  if (!text) return;
  addMessage("buyer", text);
  $("chat-input").value = "";
  setChatEnabled(false);
  try {
    await handle(await api("/api/chat", { thread_id: threadId, message: text }));
  } catch (err) {
    addMessage("system", `Something went wrong: ${err.message}`);
    setChatEnabled(true);
  }
}

// Step 1: the agent paused. Show the AgentCore buyer approval widget.
async function startCheckout(checkout) {
  const lines = checkout.line_items.map((line) => `${line.quantity} × ${line.sku}`).join(", ");
  $("order-summary").textContent = `${lines}: $${checkout.total_amount.value} ${checkout.total_amount.currency}`;
  $("checkout").hidden = false;
  $("approval-step").hidden = false;
  $("payment-step").hidden = true;
  $("checkout-error").hidden = true;
  $("retry-btn").hidden = true;
  $("cancel-btn").disabled = false;
  addMessage("system", "The agent started a checkout. Approve and pay below.");

  // Created before the first request, so Cancel also stops a step that is still loading.
  approvalController = new AbortController();
  const { signal } = approvalController;
  try {
    const { buyerApprovalUrl } = await api("/api/checkout/approval-url", { thread_id: threadId });
    if (signal.aborted) return;
    const result = await captureBuyerApproval({
      container: $("agentcore-approval"),
      buyerApprovalUrl,
      signal,
    });
    if (result.status === "CONFIRMED") {
      await startPayment(signal);
    } else {
      await finishCheckout(result.status === "REJECTED" ? "rejected" : "expired");
    }
  } catch (err) {
    if (err.name === "AbortError") return;
    showCheckoutError(err instanceof BuyerApprovalError ? `Approval widget error: ${err.code}` : err.message);
  }
}

// Step 2: the buyer approved. Show the Stripe Payment Element.
async function startPayment(signal) {
  const { partnerIntentData } = await api("/api/checkout/initiate", { thread_id: threadId });
  if (signal.aborted) return;
  if (!partnerIntentData.publishableKey) {
    // AgentCore returns the publishable key only if the Stripe credential provider has one.
    showCheckoutError(
      "AgentCore returned no Stripe publishable key. Re-run setup_stripe_connector.py, then cancel and try again."
    );
    return;
  }
  stripe = Stripe(partnerIntentData.publishableKey);
  elements = stripe.elements({ clientSecret: partnerIntentData.clientSecret });
  elements.create("payment").mount("#payment-element");
  $("approval-step").hidden = true;
  $("payment-step").hidden = false;
  $("pay-btn").disabled = false;
}

async function pay() {
  // Cancel stays off while Stripe confirms, so a paid checkout is never resumed as cancelled.
  $("pay-btn").disabled = true;
  $("cancel-btn").disabled = true;
  $("checkout-error").hidden = true;
  let error;
  try {
    ({ error } = await stripe.confirmPayment({ elements, redirect: "if_required" }));
  } catch (err) {
    error = err;
  }
  if (error) {
    showCheckoutError(error.message);
    $("pay-btn").disabled = false;
    $("cancel-btn").disabled = false;
    return;
  }
  await finishCheckout("completed");
}

// Step 3: the backend authorizes a paid checkout, then resumes the agent, which replies in chat.
async function finishCheckout(status) {
  lastStatus = status;
  $("pay-btn").disabled = true;
  $("cancel-btn").disabled = true;
  $("retry-btn").hidden = true;
  $("checkout-error").hidden = true;
  let response;
  try {
    response = await api("/api/checkout/complete", { thread_id: threadId, status });
  } catch (err) {
    // The checkout is still open on the backend: let the buyer send the same result again.
    showCheckoutError(`Could not finish checkout: ${err.message}`);
    $("retry-btn").hidden = false;
    return;
  }
  $("checkout").hidden = true;
  $("agentcore-approval").replaceChildren();
  $("payment-element").replaceChildren();
  await handle(response);
}

async function cancelCheckout() {
  approvalController?.abort();
  await finishCheckout("cancelled");
}

async function init() {
  const store = await api("/api/store");
  $("merchant").textContent = store.merchant;
  const products = store.catalog.map((p) => `${p.name} ($${p.price})`).join(", ");
  addMessage("agent", `Hi! I can help you shop. We have: ${products}. What would you like?`);
}

$("chat-form").addEventListener("submit", sendMessage);
$("pay-btn").addEventListener("click", pay);
$("cancel-btn").addEventListener("click", cancelCheckout);
$("retry-btn").addEventListener("click", () => finishCheckout(lastStatus));
init().catch((err) => addMessage("system", `Failed to load the store: ${err.message}`));
