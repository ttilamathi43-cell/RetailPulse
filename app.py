
import streamlit as st
import pandas as pd
import plotly.express as px
import os
import re
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="RetailPulse",
    page_icon="📊",
    layout="wide"
)

st.title("📊 RetailPulse")
st.subheader("Sales Forecasting & Business Intelligence")

st.write("Analyze your retail sales data easily.")

# ---------------------------------
# LOAD SAMPLE DATA
# ---------------------------------

sample_data = {
    "Product": [
        "Laptop", "Phone", "Tablet",
        "Laptop", "Phone", "Tablet"
    ],
    "Sales": [
        50000, 30000, 20000,
        45000, 35000, 25000
    ],
    "Quantity": [5, 6, 4, 4, 7, 5]
}

# ---------------------------------
# DATA UPLOAD
# ---------------------------------

st.subheader("📂 Upload Your Sales Dataset")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file, encoding="utf-8-sig")
        st.success("Uploaded dataset successfully!")

    except Exception as e:
        st.error(f"Unable to read CSV: {e}")
        st.stop()
else:
    file_path = "data/sales.csv"

    if os.path.exists(file_path):
        df = pd.read_csv(file_path, encoding="utf-8-sig")
        st.success("Loaded your saved sales.csv dataset!")

    else:
        df = pd.DataFrame(sample_data)
        st.info("Using sample sales data.")

# ---------------------------------
# COLUMN DETECTION
# ---------------------------------

def normalize(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())

aliases = {
    "product": [
        "product", "productname", "item",
        "itemname", "goods", "productid"
    ],
    "sales": [
        "sales", "revenue", "total",
        "amount", "salesamount", "totalprice",
        "totalrevenue", "amountspent"
    ],
    "quantity": [
        "quantity", "qty", "unitssold",
        "units", "count"
    ],
    "order": [
        "orderid", "ordernumber", "transactionid",
        "invoiceid"
    ],
    "date": [
        "date", "orderdate", "salesdate",
        "transactiondate", "invoicedate"
    ]
}

def find_column(columns, possible_names):
    for column in columns:
        if normalize(column) in possible_names:
            return column
    return None

product_col = find_column(
    df.columns, aliases["product"]
)

sales_col = find_column(
    df.columns, aliases["sales"]
)

quantity_col = find_column(
    df.columns, aliases["quantity"]
)

order_col = find_column(
    df.columns, aliases["order"]
)

date_col = find_column(
    df.columns, aliases["date"]
)

# ---------------------------------
# COLUMN MAPPING
# ---------------------------------

st.subheader("🔧 Dataset Column Mapping")

columns = list(df.columns)

if len(columns) == 0:
    st.error("Your CSV file has no columns.")
    st.stop()

def choose_column(label, detected):
    options = ["Not available"] + columns

    default_index = (
        options.index(detected)
        if detected in columns else 0
    )

    selected = st.selectbox(
        label,
        options,
        index=default_index
    )

    if selected == "Not available":
        return None

    return selected

product_col = choose_column(
    "Select Product Name Column",
    product_col
)

sales_col = choose_column(
    "Select Sales / Revenue Column",
    sales_col
)

quantity_col = choose_column(
    "Select Quantity Column (optional)",
    quantity_col
)

order_col = choose_column(
    "Select Order ID Column (optional)",
    order_col
)

date_col = choose_column(
    "Select Date Column (optional)",
    date_col
)

if product_col is None or sales_col is None:
    st.error(
        "Please select a Product column and a Sales column."
    )
    st.stop()

# ---------------------------------
# STANDARDIZE DATA
# ---------------------------------

df = df.copy()

df["Product"] = df[product_col].astype(str)

df["Sales"] = pd.to_numeric(
    df[sales_col].astype(str).str.replace(
        r"[₹,\s]", "", regex=True
    ),
    errors="coerce"
)

if quantity_col:
    df["Quantity"] = pd.to_numeric(
        df[quantity_col],
        errors="coerce"
    )
else:
    df["Quantity"] = 1

if order_col:
    df["OrderID"] = df[order_col]

if date_col:
    df["Date"] = pd.to_datetime(
        df[date_col],
        errors="coerce"
    )

# Remove invalid records
df = df.dropna(
    subset=["Product", "Sales"]
)

df = df[
    (df["Product"].str.strip() != "")
    & (df["Product"].str.lower() != "nan")
]

df = df[
    (df["Sales"] >= 0)
    & (df["Quantity"].notna())
    & (df["Quantity"] >= 0)
]

if df.empty:
    st.error("No valid sales records found.")
    st.stop()

# ---------------------------------
# BUSINESS METRICS
# ---------------------------------

total_revenue = df["Sales"].sum()

if order_col:
    total_orders = df["OrderID"].nunique()
    order_note = "Counted using unique Order IDs."
else:
    total_orders = len(df)
    order_note = "Estimated using the number of valid records."

total_units = df["Quantity"].sum()

# ---------------------------------
# DISPLAY METRICS
# ---------------------------------

st.subheader("📈 Business Overview")

st.metric(
    "Total Revenue",
    f"₹{total_revenue:,.2f}"
)

st.metric(
    "Total Orders",
    f"{total_orders:,}"
)

st.metric(
    "Total Units Sold",
    f"{total_units:,.0f}"
)

st.caption(order_note)

# ---------------------------------
# PRODUCT-WISE SALES CHART
# ---------------------------------

st.subheader("📊 Product-Wise Sales Analysis")

product_sales = (
    df.groupby("Product")["Sales"]
    .sum()
    .reset_index()
    .sort_values("Sales", ascending=False)
)

fig = px.bar(
    product_sales,
    x="Product",
    y="Sales",
    color="Product",
    text_auto=".2s",
    title="Sales by Product",
    labels={
        "Product": "Product Name",
        "Sales": "Revenue (₹)"
    }
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ==============================
# EXPLORATORY DATA ANALYSIS
# ==============================

st.header("📊 Exploratory Data Analysis")

# Convert Date column into datetime format
if "Date" in df.columns:

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    # Remove rows with invalid dates
    date_df = df.dropna(subset=["Date"]).copy()

    if not date_df.empty:

        # Monthly Sales Analysis
        st.subheader("Monthly Sales Trend")

        date_df["Month"] = date_df["Date"].dt.to_period("M").astype(str)

        monthly_sales = date_df.groupby("Month")["Sales"].sum().reset_index()

        fig = px.line(
            monthly_sales,
            x="Month",
            y="Sales",
            markers=True,
            title="Monthly Sales Trend"
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("No valid dates found in the dataset.")

else:
    st.info("Add a Date column to analyse monthly sales.")

# Best-selling Product
st.subheader("🏆 Best-Selling Product")

best_product = df.groupby("Product")["Sales"].sum().idxmax()

best_sales = df.groupby("Product")["Sales"].sum().max()

st.success(f"Best-selling product: {best_product}")

st.write(f"Total sales: ₹{best_sales:,.2f}")

# Sales Summary
st.subheader("Sales Summary")

st.write(f"Average Sales: ₹{df['Sales'].mean():,.2f}")
st.write(f"Highest Sale: ₹{df['Sales'].max():,.2f}")
st.write(f"Lowest Sale: ₹{df['Sales'].min():,.2f}")


# ==========================================
# MACHINE LEARNING - SALES FORECASTING
# ==========================================

st.header("🤖 Sales Forecasting")


# Create date-based features
def create_features(dates, start_date):

    dates = pd.Series(
        pd.to_datetime(dates)
    ).reset_index(drop=True)

    day_number = (dates - start_date).dt.days

    features = pd.DataFrame({
        "Day_Number": day_number,
        "Day_of_Week": dates.dt.dayofweek,
        "Month": dates.dt.month
    })

    features["Month_Sin"] = np.sin(
        2 * np.pi * features["Month"] / 12
    )

    features["Month_Cos"] = np.cos(
        2 * np.pi * features["Month"] / 12
    )

    return features


# Check whether Date column exists
if "Date" in df.columns:

    forecast_df = df.copy()

    forecast_df["Date"] = pd.to_datetime(
        forecast_df["Date"],
        errors="coerce"
    )

    forecast_df["Sales"] = pd.to_numeric(
        forecast_df["Sales"],
        errors="coerce"
    )

    forecast_df = forecast_df.dropna(
        subset=["Date", "Sales"]
    )

    # Calculate daily sales
    daily_sales = (
        forecast_df.groupby("Date")["Sales"]
        .sum()
        .reset_index()
        .sort_values("Date")
    )

    if len(daily_sales) >= 30:

        start_date = daily_sales["Date"].min()

        X = create_features(
            daily_sales["Date"],
            start_date
        )

        y = daily_sales["Sales"]

        # Chronological train-test split
        split_index = int(len(daily_sales) * 0.8)

        X_train = X.iloc[:split_index]
        X_test = X.iloc[split_index:]

        y_train = y.iloc[:split_index]
        y_test = y.iloc[split_index:]

        # Train evaluation model
        evaluation_model = LinearRegression()

        evaluation_model.fit(
            X_train,
            y_train
        )

        # Predict test data
        test_predictions = evaluation_model.predict(
            X_test
        )

        test_predictions = np.maximum(
            test_predictions,
            0
        )

        # Calculate model performance
        mae = mean_absolute_error(
            y_test,
            test_predictions
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_test,
                test_predictions
            )
        )

        # Display evaluation results
        st.subheader("📊 Model Evaluation")

        st.metric(
            "Mean Absolute Error (MAE)",
            f"₹{mae:,.2f}"
        )

        st.metric(
            "Root Mean Squared Error (RMSE)",
            f"₹{rmse:,.2f}"
        )

        # Actual vs Predicted comparison
        st.subheader(
            "Actual Sales vs Predicted Sales"
        )

        comparison_df = pd.DataFrame({
            "Date": daily_sales["Date"].iloc[
                split_index:
            ].reset_index(drop=True),

            "Actual Sales": y_test.reset_index(
                drop=True
            ),

            "Predicted Sales": test_predictions
        })

        fig_comparison = px.line(
            comparison_df,
            x="Date",
            y=["Actual Sales", "Predicted Sales"],
            markers=True,
            title="Actual vs Predicted Sales"
        )

        st.plotly_chart(
            fig_comparison,
            use_container_width=True
        )

        st.dataframe(
            comparison_df,
            use_container_width=True
        )

        # Train final model using all available data
        final_model = LinearRegression()

        final_model.fit(X, y)

        # Generate next 30 days
        future_dates = pd.date_range(
            start=daily_sales["Date"].max()
            + pd.Timedelta(days=1),
            periods=30,
            freq="D"
        )

        future_X = create_features(
            future_dates,
            start_date
        )

        future_predictions = final_model.predict(
            future_X
        )

        future_predictions = np.maximum(
            future_predictions,
            0
        )

        # Future forecast table
        future_df = pd.DataFrame({
            "Date": future_dates,
            "Predicted Sales": future_predictions
        })

        st.subheader(
            "🔮 Next 30 Days Sales Forecast"
        )

        st.write(
            "Estimated sales for next 30 days: "
            f"₹{future_predictions.sum():,.2f}"
        )

        st.dataframe(
            future_df,
            use_container_width=True
        )

        # Historical and future forecast chart
        st.subheader(
            "Historical Sales vs Future Forecast"
        )

        fig_forecast = px.line(
            daily_sales.tail(90),
            x="Date",
            y="Sales",
            title="Sales Forecast"
        )

        fig_forecast.add_scatter(
            x=future_df["Date"],
            y=future_df["Predicted Sales"],
            mode="lines",
            name="Predicted Sales",
            line=dict(dash="dash")
        )

        st.plotly_chart(
            fig_forecast,
            use_container_width=True
        )

    else:

        st.warning(
            "At least 30 daily records are required "
            "for sales forecasting."
        )

else:

    st.warning(
        "Your dataset must contain a Date column "
        "for sales forecasting."
    )



# ---------------------------------
# SALES RECORD TABLE
# ---------------------------------

st.subheader("📋 Sales Records")

st.dataframe(
    df,
    use_container_width=True
)

st.success("RetailPulse analysis completed!")
