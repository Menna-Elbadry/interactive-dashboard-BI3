import streamlit as st
import pandas as pd
import numpy as np
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx

st.set_page_config(page_title="Association Rule Analytics", page_icon="🛒", layout="wide")

st.title("🛒 Association Rule Analytics Dashboard")
st.caption("Frequent Pattern Mining • Apriori • FP-Growth • Business Insights")

SAMPLE = [
    ["Python Basics", "Data Science", "Notebook"],
    ["Python Basics", "Data Science"],
    ["SQL Guide", "Notebook", "Pen"],
    ["Python Basics", "SQL Guide", "Data Science"],
    ["Data Science", "Notebook"],
    ["Python Basics", "Notebook", "Pen"],
    ["SQL Guide", "Data Science"],
    ["Python Basics", "Data Science", "Notebook"],
    ["SQL Guide", "Notebook"],
    ["Python Basics", "SQL Guide", "Notebook", "Data Science"],
]

def load_transactions(uploaded):
    if uploaded is None:
        return SAMPLE, pd.DataFrame(
            [{"transaction_id": i + 1, "item": item} for i, basket in enumerate(SAMPLE) for item in basket]
        )
    df = pd.read_csv(uploaded)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    tx_col = next((c for c in ["transaction_id", "transaction", "order_id", "basket_id"] if c in df.columns), None)
    item_col = next((c for c in ["item", "product", "product_name"] if c in df.columns), None)
    if tx_col and item_col:
        clean = df[[tx_col, item_col]].dropna()
        transactions = clean.groupby(tx_col)[item_col].apply(lambda x: sorted(set(x.astype(str)))).tolist()
        clean.columns = ["transaction_id", "item"]
        return transactions, clean
    raise ValueError("CSV must contain transaction_id and item columns (or transaction/order_id and item/product).")

uploaded = st.sidebar.file_uploader("Upload transaction CSV (optional)", type=["csv"])
st.sidebar.markdown("**CSV format:** one row per item, with `transaction_id` and `item` columns.")
try:
    transactions, raw_df = load_transactions(uploaded)
except Exception as e:
    st.error(str(e))
    st.stop()

st.sidebar.divider()
algorithm = st.sidebar.selectbox("Mining algorithm", ["Apriori", "FP-Growth"])
min_support = st.sidebar.slider("Minimum support", 0.10, 0.90, 0.30, 0.05)
min_confidence = st.sidebar.slider("Minimum confidence", 0.10, 1.00, 0.50, 0.05)
min_lift = st.sidebar.slider("Minimum lift", 0.50, 3.00, 1.00, 0.10)

te = TransactionEncoder()
array = te.fit(transactions).transform(transactions)
basket = pd.DataFrame(array, columns=te.columns_)

miner = apriori if algorithm == "Apriori" else fpgrowth
freq = miner(basket, min_support=min_support, use_colnames=True)
if not freq.empty:
    freq["itemsets_text"] = freq["itemsets"].apply(lambda x: ", ".join(sorted(x)))
    freq["length"] = freq["itemsets"].apply(len)
    rules = association_rules(freq, metric="confidence", min_threshold=min_confidence)
    if not rules.empty:
        rules = rules[rules["lift"] >= min_lift].copy()
        rules["antecedents_text"] = rules["antecedents"].apply(lambda x: ", ".join(sorted(x)))
        rules["consequents_text"] = rules["consequents"].apply(lambda x: ", ".join(sorted(x)))
else:
    rules = pd.DataFrame()

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Core Metrics", "2. Mining Algorithms", "3. Practice Lab", "4. Market Visuals + Python"
])

with tab1:
    st.subheader("Support, Confidence & Lift")
    c1, c2, c3 = st.columns(3)
    c1.metric("Transactions", len(transactions))
    c2.metric("Unique items", len(te.columns_))
    c3.metric("Frequent itemsets", len(freq))
    st.markdown("""
    - **Support** = transactions containing X and Y ÷ all transactions.
    - **Confidence (X → Y)** = transactions containing X and Y ÷ transactions containing X.
    - **Lift** = Confidence (X → Y) ÷ Support (Y).
    """)
    st.info("Lift > 1: positive association • Lift = 1: approximately independent • Lift < 1: negative association. Association does not prove causation.")
    st.markdown("#### Interactive rule calculator")
    left, right = st.columns(2)
    with left:
        total = st.number_input("Total transactions", min_value=1, value=len(transactions))
        both = st.number_input("Transactions containing X and Y", min_value=0, max_value=int(total), value=min(3, int(total)))
        x_count = st.number_input("Transactions containing X", min_value=1, max_value=int(total), value=max(1, min(5, int(total))))
        y_count = st.number_input("Transactions containing Y", min_value=1, max_value=int(total), value=max(1, min(4, int(total))))
    support = both / total
    confidence = both / x_count
    y_support = y_count / total
    lift = confidence / y_support if y_support else 0
    with right:
        st.metric("Support (X and Y)", f"{support:.1%}")
        st.metric("Confidence (X → Y)", f"{confidence:.1%}")
        st.metric("Lift", f"{lift:.2f}")
        st.caption("Keep counts logically consistent: both cannot exceed either individual item count.")

with tab2:
    st.subheader(f"{algorithm}: Frequent Pattern Mining")
    st.write("The selected algorithm finds item combinations that appear at least as often as the minimum support threshold.")
    if freq.empty:
        st.warning("No frequent itemsets found. Lower the minimum support.")
    else:
        st.dataframe(freq[["itemsets_text", "support", "length"]].sort_values(["length", "support"], ascending=[True, False]), use_container_width=True)
        st.download_button("Download frequent itemsets CSV", freq[["itemsets_text", "support", "length"]].to_csv(index=False), "frequent_itemsets.csv", "text/csv")
    st.markdown("#### Closed and maximal frequent itemsets")
    if not freq.empty:
        sets = list(freq["itemsets"])
        supports = dict(zip(freq["itemsets"], freq["support"]))
        closed, maximal = [], []
        for itemset in sets:
            supersets = [s for s in sets if itemset < s]
            if not any(np.isclose(supports[itemset], supports[s]) for s in supersets):
                closed.append(itemset)
            if not supersets:
                maximal.append(itemset)
        summary = pd.DataFrame({
            "Itemset": [", ".join(sorted(x)) for x in sets],
            "Closed": [x in closed for x in sets],
            "Maximal": [x in maximal for x in sets]
        })
        st.dataframe(summary, use_container_width=True)
    st.markdown("#### Association rules")
    if rules.empty:
        st.warning("No rules match the current confidence and lift thresholds.")
    else:
        view = rules[["antecedents_text", "consequents_text", "support", "confidence", "lift"]].sort_values("lift", ascending=False)
        st.dataframe(view, use_container_width=True)
        st.download_button("Download association rules CSV", view.to_csv(index=False), "association_rules.csv", "text/csv")

with tab3:
    st.subheader("Practice Lab: Check your understanding")
    questions = [
        ("What does support measure?", ["How often an itemset appears in all transactions", "How often X predicts Y", "The number of products in a basket"], 0,
         "Support is the proportion of all transactions that contain the itemset."),
        ("If lift is greater than 1, what does it suggest?", ["No relationship", "Positive association", "Proof that X causes Y"], 1,
         "Lift above 1 suggests X and Y occur together more often than expected under independence; it does not prove causation."),
        ("Is confidence(X → Y) always equal to confidence(Y → X)?", ["Yes", "No"], 1,
         "No. The denominator changes with the direction of the rule.")
    ]
    for i, (q, opts, answer, explanation) in enumerate(questions):
        choice = st.radio(q, opts, key=f"q{i}")
        if st.button("Check answer", key=f"check{i}"):
            if opts.index(choice) == answer:
                st.success("Correct!")
            else:
                st.error("Not quite. Try again.")
            st.caption(explanation)
    st.markdown("#### Dataset preview")
    st.dataframe(raw_df, use_container_width=True)

with tab4:
    st.subheader("Market Visuals & Business Interpretation")
    if not freq.empty:
        singles = freq[freq["length"] == 1].copy()
        if not singles.empty:
            singles["item"] = singles["itemsets"].apply(lambda x: next(iter(x)))
            fig = px.bar(singles.sort_values("support", ascending=False), x="item", y="support",
                         title="Product support", labels={"support": "Support", "item": "Product"})
            st.plotly_chart(fig, use_container_width=True)
        if not rules.empty:
            st.markdown("#### Association rule heatmap")
            heat = rules.pivot_table(index="antecedents_text", columns="consequents_text", values="lift", aggfunc="max")
            st.plotly_chart(px.imshow(heat, aspect="auto", color_continuous_scale="Blues", title="Lift by rule"), use_container_width=True)
            st.markdown("#### Product relationship network")
            G = nx.DiGraph()
            for _, row in rules.iterrows():
                G.add_edge(row["antecedents_text"], row["consequents_text"], weight=float(row["lift"]))
            pos = nx.spring_layout(G, seed=7)
            edge_x, edge_y = [], []
            for a, b in G.edges():
                x0, y0 = pos[a]; x1, y1 = pos[b]
                edge_x += [x0, x1, None]; edge_y += [y0, y1, None]
            nodes = list(G.nodes())
            node_x = [pos[n][0] for n in nodes]; node_y = [pos[n][1] for n in nodes]
            net = go.Figure()
            net.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines", hoverinfo="none"))
            net.add_trace(go.Scatter(x=node_x, y=node_y, mode="markers+text", text=nodes, textposition="top center", hoverinfo="text"))
            net.update_layout(title="Directed association network", showlegend=False, xaxis=dict(visible=False), yaxis=dict(visible=False))
            st.plotly_chart(net, use_container_width=True)
            st.markdown("#### Business recommendations")
            best = rules.sort_values("lift", ascending=False).head(3)
            for _, r in best.iterrows():
                st.write(f"Consider testing a bundle or cross-promotion for **{r['antecedents_text']} → {r['consequents_text']}** (lift {r['lift']:.2f}, confidence {r['confidence']:.0%}). Validate with a controlled campaign before making a final decision.")
        else:
            st.info("Lower the confidence/lift thresholds to display rules and relationship visuals.")
    else:
        st.info("Lower the minimum support to generate frequent itemsets and market visuals.")

st.divider()
st.caption("Educational demonstration using sample transactions. Results depend on the uploaded data and selected thresholds.")
