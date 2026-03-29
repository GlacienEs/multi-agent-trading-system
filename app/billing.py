import os
import stripe

stripe.api_key = os.getenv("STRIPE_SECRET_KEY", "")

PLANS = {
    "starter": {
        "name": "Starter",
        "price": "29€ / mois",
        "credits": 20,
        "price_id": os.getenv("STRIPE_PRICE_STARTER", ""),
    },
    "pro": {
        "name": "Pro",
        "price": "79€ / mois",
        "credits": 100,
        "price_id": os.getenv("STRIPE_PRICE_PRO", ""),
    },
}


def create_checkout_link(user_id: int, plan_key: str, success_url: str, cancel_url: str) -> str:
    plan = PLANS.get(plan_key)
    if not plan or not plan["price_id"]:
        return ""
    try:
        session = stripe.checkout.Session.create(
            payment_method_types=["card"],
            line_items=[{"price": plan["price_id"], "quantity": 1}],
            mode="subscription",
            success_url=success_url,
            cancel_url=cancel_url,
            metadata={"user_id": str(user_id), "plan": plan_key, "credits": str(plan["credits"])},
        )
        return session.url
    except Exception as e:
        return ""
