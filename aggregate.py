"""ISM2411 Lab 15 — Lucas Barrett."""

from calendar import month_abbr, month_name
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter


BASE_DIR = Path(__file__).resolve().parent
CHARTS_DIR = BASE_DIR / "charts"
CHARTS_DIR.mkdir(exist_ok=True)

df = pd.read_csv(BASE_DIR / "data" / "clean_sales.csv")
df["order_date"] = pd.to_datetime(df["order_date"], format="%Y-%m-%d", errors="coerce")

sns.set_theme(style="whitegrid")
blue = "#176B87"
teal = "#368C80"
muted_blue = "#82AEC2"
dollars = FuncFormatter(lambda value, _: f"${value:,.0f}")
revenue_thousands = FuncFormatter(lambda value, _: f"${value / 1_000:,.0f}k")


# Q1. Which region brought in the most revenue?
# Rows with no recorded region are excluded from the regional comparisons.
regional_revenue = (
    df.groupby("region")["revenue"].sum().reset_index()
    .sort_values("revenue", ascending=False)
)
top_region = regional_revenue.iloc[0]

fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
bars = ax.bar(
    regional_revenue["region"],
    regional_revenue["revenue"],
    color=[blue] + [muted_blue] * (len(regional_revenue) - 1),
)
ax.bar_label(bars, labels=[f"${value:,.0f}" for value in regional_revenue["revenue"]], padding=5)
ax.set(title="Revenue by region", xlabel="Region", ylabel="Total revenue (USD)")
ax.yaxis.set_major_formatter(revenue_thousands)
ax.set_ylim(0, regional_revenue["revenue"].max() * 1.16)
ax.xaxis.grid(False)
fig.savefig(CHARTS_DIR / "q1_revenue_by_region.png", dpi=160)
plt.close(fig)

# South led the four named regions with $605,454.95 in revenue.
print(f"{top_region['region']} led with ${top_region['revenue']:,.2f} in revenue.")


# Q2. Which month had the highest revenue from dated orders?
# The 12-month average uses dated orders only, since undated rows have no month.
df["month"] = df["order_date"].dt.month
months = range(1, 13)
monthly_revenue = df.groupby("month")["revenue"].sum().reindex(months, fill_value=0)
peak_month = int(monthly_revenue.idxmax())
monthly_average = monthly_revenue.mean()
peak_above_average = (monthly_revenue.loc[peak_month] / monthly_average - 1) * 100

fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
ax.plot(monthly_revenue.index, monthly_revenue, marker="o", color=blue, linewidth=2)
ax.axhline(monthly_average, linestyle="--", color="#566579", label="Monthly average")
ax.scatter(peak_month, monthly_revenue.loc[peak_month], color=teal, s=75, zorder=3)
ax.set(title="Monthly revenue from dated orders", xlabel="Month", ylabel="Total revenue (USD)")
ax.set_xticks(list(months), [month_abbr[month] for month in months])
ax.yaxis.set_major_formatter(revenue_thousands)
ax.set_ylim(0, monthly_revenue.max() * 1.15)
ax.xaxis.grid(False)
ax.legend(loc="lower right")
fig.savefig(CHARTS_DIR / "q2_monthly_trend.png", dpi=160)
plt.close(fig)

# December peaked at $199,684.11, which was 26.5% above the 12-month average.
print(f"{month_name[peak_month]} peaked at ${monthly_revenue.loc[peak_month]:,.2f}, "
      f"{peak_above_average:.1f}% above the monthly average.")


# Q3. How are order values distributed, and what is a typical order worth?
order_revenue = df["revenue"]
median_order = order_revenue.median()
mean_order = order_revenue.mean()

fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
# Seaborn's histplot lets me choose a fill, outline, and transparency in one call.
sns.histplot(order_revenue, bins=20, color=blue, edgecolor="white", alpha=0.8, ax=ax)
ax.axvline(median_order, color="#152B44", label=f"Median ${median_order:,.2f}", linewidth=2)
ax.axvline(mean_order, color="#AD4C19", label=f"Mean ${mean_order:,.2f}", linestyle="--", linewidth=2)
ax.set(title="Order size distribution", xlabel="Order revenue (USD)", ylabel="Number of orders")
ax.xaxis.set_major_formatter(dollars)
ax.xaxis.grid(False)
ax.legend()
fig.savefig(CHARTS_DIR / "q3_order_distribution.png", dpi=160)
plt.close(fig)

print(f"Median order size: ${median_order:,.2f}")
print(f"Mean order size: ${mean_order:,.2f}")
# The distribution is right-skewed, so the median better represents a typical
# order because a small number of high-value orders pull the mean upward.


# Q4. Which categories have the highest typical order value for an upsell campaign?
# A sorted horizontal bar chart makes category medians easy to rank and leaves
# room for long labels, including Office Supplies.
category_medians = df.groupby("product_category")["revenue"].median().sort_values()
top_category = category_medians.idxmax()

fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
bars = ax.barh(
    category_medians.index,
    category_medians,
    color=[teal if category == top_category else muted_blue for category in category_medians.index],
)
ax.bar_label(bars, labels=[f"${value:,.2f}" for value in category_medians], padding=5)
ax.set(
    title="Typical order value by product category",
    xlabel="Median order revenue (USD)",
    ylabel="Product category",
)
ax.xaxis.set_major_formatter(dollars)
ax.set_xlim(0, category_medians.max() * 1.22)
ax.yaxis.grid(False)
fig.savefig(CHARTS_DIR / "q4_custom.png", dpi=160)
plt.close(fig)

# Electronics has the highest median at $610.99, making it a starting point
# for testing add-on offers aimed at higher-value purchases.


# Exercise 6. How do regional order volume and average order value compare?
region_summary = df.groupby("region").agg(
    total_revenue=("revenue", "sum"),
    order_count=("order_id", "count"),
)
region_summary["average_order_value"] = (
    region_summary["total_revenue"] / region_summary["order_count"]
)
print("\nRegional summary")
print(region_summary.round(2).to_string())

# South had the most orders (1,465). North had the highest average order value ($454.00).


# Self-assessment
# 1. Q1 and Q4 put dollar labels on the bars so the leaders stand out right away.
#    Q2 marks the peak and shows the average for comparison. Q3 takes longer
#    because the mean and median are close together on the full dollar scale.
#    A zoomed inset could make that gap easier to see while keeping the long tail visible.
#
# 2. Q1: South brought in $605,454.95, 28.6% above the $470,758.98 average
#    across the four named regions.
#    Q2: December brought in $199,684.11, 26.5% above the $157,883.43 monthly
#    average for orders with a recorded date.
#    Q3: The mean order was $409.32, 182.3% above the $144.99 median,
#    because a relatively small number of large orders lifted the average.
#
# 3. The trickiest part was deciding what to do with orders missing a date
#    or region. I kept them in the order-size analysis and left them out of
#    comparisons that needed the missing field. I'll apply that same approach
#    in the capstone and state which orders each comparison covers.
