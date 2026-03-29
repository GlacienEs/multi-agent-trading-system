import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import datetime
import streamlit as st
from app.auth import register, login, get_balance, deduct_credit, save_analysis, get_user_analyses
from app.billing import PLANS, create_checkout_link

st.set_page_config(page_title="Trading Signals AI", page_icon="📈", layout="wide")

SIGNAL_COLORS = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡"}


def show_login_page():
    st.title("📈 Trading Signals AI")
    st.markdown("*Signaux de trading basés sur une analyse multi-agents IA*")
    st.divider()

    tab1, tab2 = st.tabs(["Connexion", "Inscription"])

    with tab1:
        with st.form("login_form"):
            email = st.text_input("Email")
            password = st.text_input("Mot de passe", type="password")
            submitted = st.form_submit_button("Se connecter")
            if submitted:
                result = login(email, password)
                if result["success"]:
                    st.session_state["user_id"] = result["user_id"]
                    st.session_state["email"] = result["email"]
                    st.rerun()
                else:
                    st.error(result["error"])

    with tab2:
        with st.form("register_form"):
            email = st.text_input("Email")
            password = st.text_input("Mot de passe", type="password")
            submitted = st.form_submit_button("Créer un compte")
            if submitted:
                result = register(email, password)
                if result["success"]:
                    st.success("Compte créé ! 3 crédits offerts. Connectez-vous.")
                else:
                    st.error(result["error"])


def show_dashboard():
    user_id = st.session_state["user_id"]
    email = st.session_state["email"]
    balance = get_balance(user_id)

    with st.sidebar:
        st.markdown(f"**{email}**")
        st.metric("Crédits restants", balance)
        st.divider()
        page = st.radio("Navigation", ["Nouvelle analyse", "Historique", "Tarifs"])
        st.divider()
        if st.button("Déconnexion"):
            st.session_state.clear()
            st.rerun()

    if page == "Nouvelle analyse":
        show_analysis_page(user_id, balance)
    elif page == "Historique":
        show_history_page(user_id)
    elif page == "Tarifs":
        show_pricing_page(user_id)


def show_analysis_page(user_id: int, balance: int):
    st.title("Nouvelle analyse")

    col1, col2 = st.columns(2)
    with col1:
        ticker = st.text_input("Ticker (ex: NVDA, AAPL, TSLA)", value="NVDA").upper().strip()
    with col2:
        max_date = datetime.date.today() - datetime.timedelta(days=1)
        trade_date = st.date_input("Date d'analyse", value=max_date, max_value=max_date)

    if balance == 0:
        st.warning("Vous n'avez plus de crédits. Achetez un plan pour continuer.")
        if st.button("Voir les tarifs"):
            st.session_state["page"] = "Tarifs"
            st.rerun()
        return

    if st.button("Lancer l'analyse", type="primary", disabled=(not ticker)):
        if not ticker:
            st.error("Entrez un ticker valide.")
            return

        with st.spinner(f"Analyse de {ticker} en cours... (2-5 minutes)"):
            try:
                from app.main import run_analysis
                result = run_analysis(ticker, trade_date.strftime('%Y-%m-%d'))
                deduct_credit(user_id)
                save_analysis(user_id, ticker, str(trade_date), result["signal"], result["final_decision"])
                st.session_state["last_result"] = result
            except Exception as e:
                st.error(f"Erreur lors de l'analyse : {e}")
                return

    if "last_result" in st.session_state:
        result = st.session_state["last_result"]
        signal = result["signal"]
        emoji = SIGNAL_COLORS.get(signal, "⚪")

        st.divider()
        st.markdown(f"## {emoji} Signal : **{signal}** — {result['ticker']} ({result['trade_date']})")
        st.divider()

        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
            "Marché", "Sentiment", "News", "Fondamentaux", "Débat / Plan", "Décision finale"
        ])
        with tab1:
            st.markdown(result["market_report"])
        with tab2:
            st.markdown(result["sentiment_report"])
        with tab3:
            st.markdown(result["news_report"])
        with tab4:
            st.markdown(result["fundamentals_report"])
        with tab5:
            st.markdown("### Plan d'investissement")
            st.markdown(result["investment_plan"])
            st.markdown("### Proposition du Trader")
            st.markdown(result["trader_plan"])
            st.markdown("### Débat de gestion des risques")
            st.markdown(result["risk_debate"])
        with tab6:
            st.markdown(result["final_decision"])


def show_history_page(user_id: int):
    st.title("Historique des analyses")
    analyses = get_user_analyses(user_id)
    if not analyses:
        st.info("Aucune analyse effectuée pour le moment.")
        return

    for a in analyses:
        emoji = SIGNAL_COLORS.get(a["signal"], "⚪")
        st.markdown(f"{emoji} **{a['ticker']}** — {a['trade_date']} — Signal : **{a['signal']}** *(le {a['created_at'][:10]})*")


def show_pricing_page(user_id: int):
    st.title("Tarifs")
    st.markdown("*Avertissement : Ce service est fourni à titre informatif uniquement. Il ne constitue pas un conseil en investissement.*")
    st.divider()

    col1, col2 = st.columns(2)
    for col, (key, plan) in zip([col1, col2], PLANS.items()):
        with col:
            st.markdown(f"### {plan['name']}")
            st.markdown(f"**{plan['price']}**")
            st.markdown(f"✅ {plan['credits']} analyses / mois")
            st.markdown("✅ Accès au dashboard")
            st.markdown("✅ Historique complet")
            if plan["price_id"]:
                link = create_checkout_link(
                    user_id, key,
                    success_url="http://localhost:8501/?payment=success",
                    cancel_url="http://localhost:8501/?payment=cancel"
                )
                if link:
                    st.link_button(f"Choisir {plan['name']}", link)
                else:
                    st.button(f"Choisir {plan['name']}", disabled=True)
            else:
                st.caption("Configurez STRIPE_PRICE_ID dans .env pour activer.")

    st.divider()
    st.caption("Les paiements sont sécurisés par Stripe. Annulation possible à tout moment.")


def main():
    if "user_id" not in st.session_state:
        show_login_page()
    else:
        show_dashboard()


if __name__ == "__main__":
    main()
