import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Online Retail Dashboard",
    layout="wide"
)

st.title("Online Retail Analytics Dashboard")
st.caption("UCI Online Retail II | Audience: 18–35 years")

df = pd.read_csv(
    "data/retail_dashboard.csv",
    dtype={"Invoice": str, "StockCode": str}
)

countries = sorted(df["Country"].dropna().unique())

country = st.sidebar.selectbox(
    "Select Country",
    ["All Countries"] + countries
)

if country != "All Countries":
    df = df[df["Country"] == country]

# DATE RANGE FILTER
df["InvoiceDate"] = pd.to_datetime(
    df["InvoiceDate"], errors="coerce"
)

min_date = df["InvoiceDate"].min().date()
max_date = df["InvoiceDate"].max().date()

date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_date, end_date = date_range

    df = df[
        df["InvoiceDate"].dt.date.between(
            start_date, end_date
        )
    ]

tab1, tab2, tab3, tab4 = st.tabs([
    "Retail Overview",
    "ML Suitability",
    "Recommendation Models",
    "Market Basket Analysis"
])

with tab1:
    st.header("Retail Overview")
    st.metric("Total Orders", df["Invoice"].nunique())

with tab2:
    st.header("Machine Learning Suitability")

with tab3:
    st.header("Recommendation Models")

with tab4:
    st.header("Market Basket Analysis")


# RETAIL OVERVIEW CHARTS
with tab1:
    st.subheader("Retail Statistics")

    basket = df.groupby("Invoice")["StockCode"].nunique()
    avg_basket = basket.mean() if len(basket) else 0

    st.metric("Average Basket Size", f"{avg_basket:.2f}")

    st.subheader("Top 10 Products")

    top_products = (
        df.groupby("Description")["Invoice"]
        .nunique()
        .nlargest(10)
        .sort_values()
    )

    
    import plotly.express as px

    top_df = top_products.reset_index(name="Orders")

    fig = px.bar(
        top_df,
        x="Orders",
        y="Description",
        orientation="h",
        text="Orders"
    )

    fig.update_layout(
        height=550,
        margin=dict(l=300, r=40, t=20, b=40),
        xaxis_title="Number of Orders",
        yaxis_title="",
        yaxis=dict(automargin=True)
    )

    st.plotly_chart(fig, use_container_width=True)


    st.subheader("Monthly Order Trends")

    dates = pd.to_datetime(df["InvoiceDate"])

    monthly = (
        df.assign(Month=dates.dt.to_period("M").astype(str))
        .groupby("Month")["Invoice"]
        .nunique()
        .sort_index()
    )

    st.line_chart(monthly)


# ML SUITABILITY TAB
with tab2:
    st.subheader("Dataset Suitability for Machine Learning")

    stats = pd.read_csv("data/ml_stats.csv").iloc[0]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Customers", f"{stats['Customers']:,.0f}")
    c2.metric("Products", f"{stats['Products']:,.0f}")
    c3.metric("Interactions", f"{stats['Interactions']:,.0f}")
    c4.metric("Sparsity", f"{stats['Sparsity']:.2f}%")

    st.subheader("Why is this dataset suitable?")

    st.write(
        "The dataset contains customer purchase histories "
        "and product information, making it suitable for "
        "collaborative filtering and Market Basket Analysis."
    )

    st.warning(
        "The user-item matrix is highly sparse (98.62%), "
        "which may limit recommendation accuracy."
    )

    st.caption(
        "ML statistics use the full first worksheet "
        "and are not affected by the country filter."
    )


# RECOMMENDATION MODELS TAB
with tab3:
    st.subheader("User-User vs Item-Item Performance")

    models = pd.read_csv("data/model_results.csv")

    metrics = ["User-User", "Item-Item"]

    st.bar_chart(
        models,
        x="Metric",
        y=metrics,
        stack=False
    )

    st.subheader("Evaluation Results")
    st.dataframe(models, hide_index=True)

    selected_metric = st.selectbox(
        "Explore a metric",
        models["Metric"].tolist()
    )

    selected = models[
        models["Metric"] == selected_metric
    ].iloc[0]

    c1, c2 = st.columns(2)
    c1.metric("User-User", f"{selected['User-User']:.4f}")
    c2.metric("Item-Item", f"{selected['Item-Item']:.4f}")

    st.caption(
        "Results are based on 2,522 eligible test customers "
        "from the first worksheet."
    )


# MARKET BASKET ANALYSIS TAB
with tab4:
    st.subheader("Apriori vs ECLAT")

    perf = pd.read_csv("data/performance.csv")

    st.dataframe(perf, hide_index=True)

    st.subheader("Execution Time")
    st.bar_chart(
        perf,
        x="Algorithm",
        y="Execution Time (s)"
    )

    st.subheader("Peak Traced Memory")
    st.bar_chart(
        perf,
        x="Algorithm",
        y="Peak Traced Memory (MB)"
    )

    st.subheader("Association Rules")

    rules = pd.read_csv("data/association_rules.csv")

    confidence = st.slider(
        "Minimum Confidence",
        min_value=0.40,
        max_value=0.80,
        value=0.40,
        step=0.05
    )

    filtered = rules[
        rules["confidence"] >= confidence
    ].sort_values("lift", ascending=False)

    st.metric("Matching Rules", len(filtered))

    st.dataframe(filtered, hide_index=True)

    st.caption(
        "Rules are based on the full transaction dataset. "
        "The country filter does not change these results."
    )


with tab4:
    st.subheader("Support vs Confidence")
    st.scatter_chart(
        filtered,
        x="support",
        y="confidence",
        color="lift",
        height=450
    )
    st.caption(
        "Each point represents an association rule. "
        "Colour indicates the lift value."
    )










# TOP ASSOCIATION RULES CHART
with tab4:
    st.subheader("Top 10 Association Rules by Lift")

    top10 = filtered.nlargest(10, "lift").copy()

    top10["Rule"] = (
        top10["Antecedent Name"].str.slice(0, 25)
        + " → " +
        top10["Consequent Name"].str.slice(0, 25)
    )

    st.bar_chart(
        top10.set_index("Rule")["lift"].sort_values(),
        horizontal=True
    )




with tab2:
    st.subheader("Customer Purchase Behaviour")
    known = df.dropna(subset=["Customer ID"])
    customer_orders = (
        known.groupby("Customer ID")["Invoice"]
        .nunique()
    )

    one_order = (customer_orders == 1).sum()
    repeat_orders = (customer_orders >= 2).sum()

    repeat_data = pd.DataFrame({
        "Customer Group": [
            "One Order",
            "Two or More Orders"
        ],
        "Customers": [one_order, repeat_orders]
    })
    st.bar_chart(
        repeat_data,
        x="Customer Group",
        y="Customers"
    )

    st.caption(
        "Based on customers with known IDs in "
        "the currently selected country."
    )
