
# ------------------------------------------------------------
# Capstone Project SimpliLearn Purdue University 
# Course Advanced Generative AI
# David Knecht May/June 2026 
# ------------------------------------------------------------

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import uuid


from memory.supabase_memory import get_memory_context, save_interaction

# Import agent worfklow
from agents.agents import workflow

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "sales_data.csv"
# ------------------------------------------------------------
# Page setup - only needed in app.py
# ------------------------------------------------------------
#st.set_page_config(
#    page_title="InsightForge Sales Dashboard",
#    page_icon="📊",
#    layout="wide"
#)


# ------------------------------------------------------------
# Load data
# ------------------------------------------------------------
@st.cache_data
def load_data(path):
    df = pd.read_csv(path, encoding="utf-8")
    df["Date"] = pd.to_datetime(df["Date"])
    df["Quarter"] = df["Date"].dt.to_period("Q").astype(str)

    age_bins = [18, 21, 26, 31, 36, 41, 46, 51, 56, 61, 66, 100]
    age_labels = [
        "18-20", "21-25", "26-30", "31-35", "36-40", "41-45",
        "46-50", "51-55", "56-60", "61-65", "66-99"
    ]

    df["Age_Group"] = pd.cut(
        df["Customer_Age"],
        bins=age_bins,
        labels=age_labels,
        right=False
    )

    return df


uploaded_file = st.sidebar.file_uploader("Upload sales_data.csv", type=["csv"])

if uploaded_file is not None:
    df = load_data(uploaded_file)
else:
    df = load_data(DATA_PATH)

def render_dashboard(workflow):
  
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    
    # ------------------------------------------------------------
    # Integrate Question Input Window
    # ------------------------------------------------------------
    
    # here we have to work on - the agents have to consume the user_input
    st.divider()
    
    st.subheader("InsightForge")
    
    user_input = st.text_input(
        "InsightForge is your Business Intelligence Assistant. Consult it for Sales Data Analysis:"
    )
    
    if st.button("Submit"):
        
        if not user_input.strip():
            st.warning("Please enter a query.")
        
        else:
            with st.spinner("InsightForge is thinking..."):
                
                memory_context = get_memory_context(
                    st.session_state.session_id
                )
                
                result = workflow.invoke({
                    "user_input": user_input,
                    "response": "",
                    "classification": "",
                    "analysis_method":"",
                    "sales_data_result": "",
                    "forecast_result": "",
                    "analysis_response":"",
                    "memory_context": memory_context,
                    "summary": "",
                    "error": ""
                })
    
        st.write(result["response"])
        
        save_interaction(
            session_id=st.session_state.session_id,
            user_input=user_input,
            assistant_response=result["response"]
        )
    
    st.divider()

    
    # ------------------------------------------------------------
    # Sidebar filters
    # ------------------------------------------------------------
    st.sidebar.header("Filters")
    
    regions = sorted(df["Region"].dropna().unique())
    products = sorted(df["Product"].dropna().unique())
    genders = sorted(df["Customer_Gender"].dropna().unique())
    
    selected_regions = st.sidebar.multiselect(
        "Region",
        options=regions,
        default=regions
    )
    
    selected_products = st.sidebar.multiselect(
        "Product",
        options=products,
        default=products
    )
    
    selected_genders = st.sidebar.multiselect(
        "Gender",
        options=genders,
        default=genders
    )
    
    min_date = df["Date"].min().date()
    max_date = df["Date"].max().date()
    
    selected_date_range = st.sidebar.date_input(
        "Date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )
    
    if len(selected_date_range) == 2:
        start_date, end_date = selected_date_range
    
        start_date = pd.to_datetime(start_date)
        end_date = pd.to_datetime(end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    
        filtered_df = df[
            (df["Region"].isin(selected_regions)) &
            (df["Product"].isin(selected_products)) &
            (df["Customer_Gender"].isin(selected_genders)) &
            (df["Date"].between(start_date, end_date))
        ].copy()
    else:
        filtered_df = df[
            (df["Region"].isin(selected_regions)) &
            (df["Product"].isin(selected_products)) &
            (df["Customer_Gender"].isin(selected_genders))
        ].copy()
        
    # ------------------------------------------------------------
    # Create complete-quarter dataset for trend charts
    # ------------------------------------------------------------
    
    complete_quarters_df = filtered_df.copy()
    
    complete_quarters_df["Quarter_Period"] = (
        complete_quarters_df["Date"].dt.to_period("Q")
    )
    
    start_quarter = complete_quarters_df["Date"].min().to_period("Q")
    end_quarter = complete_quarters_df["Date"].max().to_period("Q")
    
    complete_quarters_df = complete_quarters_df[
        (complete_quarters_df["Quarter_Period"] > start_quarter) &
        (complete_quarters_df["Quarter_Period"] < end_quarter)
    ].copy()
    
    complete_quarters_df["Quarter"] = (
        complete_quarters_df["Quarter_Period"].astype(str)
    )
    # DEBUG: Verify date filtering
    st.write("Filtered date range:")
    st.write(filtered_df["Date"].min(), filtered_df["Date"].max())
    
    st.write("Rows after filtering:", len(filtered_df))
    
    # ------------------------------------------------------------
    # KPI section
    # ------------------------------------------------------------
    st.subheader("Dashboard Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    col1.metric("Total Sales", f"{filtered_df['Sales'].sum():,.0f}")
    col2.metric("Average Satisfaction", f"{filtered_df['Customer_Satisfaction'].mean():.2f}")
    col3.metric("Number of Transactions", f"{len(filtered_df):,.0f}")
    col4.metric("Average Customer Age", f"{filtered_df['Customer_Age'].mean():.1f}")
    
    st.divider()
    
    # ------------------------------------------------------------
    # Tables
    # ------------------------------------------------------------
    st.subheader("Sales Tables")
    
    # first visualisation
    sales_per_region_product = filtered_df.pivot_table(
        values="Sales",
        index="Region",
        columns="Product",
        aggfunc="sum",
        fill_value=0
    )
    
    st.markdown("#### Sales by Region and Product")
    st.dataframe(
        sales_per_region_product.style
            .format("{:,.0f}")
            .highlight_max(axis=0, color="lightgreen"),
        use_container_width=True
    )
    
    # second visualisation
    sales_per_age_gender_product = filtered_df.pivot_table(
        values="Sales",
        index="Age_Group",
        columns=["Product", "Customer_Gender"],
        aggfunc="sum",
        fill_value=0,
        observed=False
    )
    
    st.markdown("#### Sales by Age Group, Product and Gender")
    st.dataframe(
        sales_per_age_gender_product.style
            .format("{:,.0f}")
            .highlight_max(axis=0, color="lightgreen"),
        use_container_width=True
    )
    
    st.divider()
    
    # ------------------------------------------------------------
    # Sales charts
    # ------------------------------------------------------------
    st.subheader("Sales Visualizations")
    
    
    
    
    # new visualisation starting here
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Total Sales by Product and Region")
    
        sales_by_region_product = (
            filtered_df.groupby(["Region", "Product"])["Sales"]
            .sum()
            .unstack(fill_value=0)
        )
    
        fig, ax = plt.subplots(figsize=(10, 5))
        sales_by_region_product.plot(kind="bar", ax=ax)
    
        ax.set_title("Total Sales by Product and Region")
        ax.set_xlabel("Region")
        ax.set_ylabel("Total Sales")
        ax.legend(title="Product")
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
    
        st.pyplot(fig)
    
    with col2:
        st.markdown("#### Quarterly Sales Trend by Product")
    
        quarterly_sales_product = (
            complete_quarters_df.groupby(["Quarter", "Product"])["Sales"]
            .sum()
            .unstack(fill_value=0)
            .sort_index()
        )
    
        fig, ax = plt.subplots(figsize=(10, 5))
        quarterly_sales_product.plot(kind="line", marker="o", ax=ax)
    
        ax.set_title("Quarterly Sales Trend by Product")
        ax.set_xlabel("Quarter")
        ax.set_ylabel("Total Sales")
        ax.legend(title="Product")
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
    
        st.pyplot(fig)
    
    # new visualisation
    
    st.markdown("#### Quarterly Sales Trend by Region")
    
    quarterly_sales_region = (
        complete_quarters_df.groupby(["Quarter", "Region"])["Sales"]
        .sum()
        .unstack(fill_value=0)
        .sort_index()
    )
    
    fig, ax = plt.subplots(figsize=(12, 5))
    quarterly_sales_region.plot(kind="line", marker="o", ax=ax)
    
    ax.set_title("Quarterly Sales Trend by Region")
    ax.set_xlabel("Quarter")
    ax.set_ylabel("Total Sales")
    ax.legend(title="Region")
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    
    st.pyplot(fig)
    
    st.divider()
    
    # ------------------------------------------------------------
    # Customer satisfaction
    # ------------------------------------------------------------
    st.subheader("Customer Satisfaction")
    
    # new visualisation starting here
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Average Satisfaction by Product and Gender")
    
        satisfaction_by_gender_product = (
            filtered_df.groupby(["Customer_Gender", "Product"])["Customer_Satisfaction"]
            .mean()
            .unstack()
        )
    
        fig, ax = plt.subplots(figsize=(10, 5))
        satisfaction_by_gender_product.plot(kind="bar", ax=ax)
    
        ax.set_title("Average Satisfaction by Product and Gender")
        ax.set_xlabel("Gender")
        ax.set_ylabel("Average Satisfaction")
        ax.legend(title="Product")
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
    
        st.pyplot(fig)
    
    with col2:
        st.markdown("#### Average Customer Age by Gender")
    
        customer_gender_age = filtered_df.groupby("Customer_Gender")["Customer_Age"].mean()
    
        st.dataframe(
            customer_gender_age.to_frame("Average Customer Age").style.format("{:.1f}"),
            use_container_width=True
        )
    
    satisfaction_per_age_gender_product = filtered_df.pivot_table(
        values="Customer_Satisfaction",
        index="Age_Group",
        columns=["Product", "Customer_Gender"],
        aggfunc="mean",
        observed=False
    )
    
    # new visualisation starting here
    
    st.markdown("#### Satisfaction by Age Group, Product and Gender")
    st.dataframe(
        satisfaction_per_age_gender_product.style
            .format("{:.2f}")
            .highlight_max(axis=0, color="lightgreen"),
        use_container_width=True
    )
    
    # ------------------------------------------------------------
    # Raw data
    # ------------------------------------------------------------
    with st.expander("Show raw data"):
        st.dataframe(filtered_df, use_container_width=True)




