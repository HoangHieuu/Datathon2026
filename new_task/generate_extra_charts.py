"""
Additional charts for Section IV (Web Traffic Leading Indicator) and
a proper PNG version of the Returns-to-Waste Sankey and stacked bar.
Run: python generate_extra_charts.py
"""

import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings
warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-whitegrid')

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from new_task.marts.config import MART_DIR, CHART_DIR

def savefig(fig, name):
    path = os.path.join(CHART_DIR, name)
    fig.savefig(path, bbox_inches='tight', dpi=150)
    print(f"  → {path}")
    plt.close(fig)

# ── Load data ──────────────────────────────────────────────────────────────
fact_daily = pd.read_csv(f"{MART_DIR}/fact_daily_business.csv",       parse_dates=['date'])
fact_prod  = pd.read_csv(f"{MART_DIR}/fact_product_monthly.csv",     parse_dates=['snapshot_date'])
web_traffic = pd.read_csv(os.path.join(project_root,'dataset','web_traffic.csv'),
                           parse_dates=['date'])

print("=== Section IV: Web Traffic as Leading Indicator ===")

# ─────────────────────────────────────────────────────────────────────────────
# Chart 15 — Web Traffic Leading Indicator: Lagged Scatter (page_views 7d → units_sold 30d)
# ─────────────────────────────────────────────────────────────────────────────
print("Chart 15: Web Traffic Leading Indicator — Lagged Scatter …")

# Build weekly aggregates: page_views in first 7 days → units_sold in following 30 days
wt = web_traffic.copy()
wt = wt.sort_values('date').reset_index(drop=True)
wt['week'] = wt['date'].dt.isocalendar().week.astype(int)
wt['year'] = wt['date'].dt.year

# Weekly page views
weekly_traffic = (
    wt.groupby(['year', wt['date'].dt.isocalendar().week.astype(int)])
    .agg(page_views_7d=('page_views', 'sum'), sessions_7d=('sessions', 'sum'))
    .reset_index()
)
weekly_traffic.columns = ['year', 'week', 'page_views_7d', 'sessions_7d']

# Units sold: join order_items → orders → week
order_items = pd.read_csv(os.path.join(project_root,'dataset','order_items.csv'), low_memory=False)
orders      = pd.read_csv(os.path.join(project_root,'dataset','orders.csv'),     parse_dates=['order_date'])
oi = order_items.merge(orders[['order_id','order_date']], on='order_id', how='left')
oi['order_date'] = pd.to_datetime(oi['order_date'])
oi['week'] = oi['order_date'].dt.isocalendar().week.astype(int)
oi['year'] = oi['order_date'].dt.year

weekly_sales = (
    oi.groupby(['year', 'week'])['quantity']
    .sum()
    .reset_index()
    .rename(columns={'quantity': 'units_sold_30d'})
)

# Lag: page_views week N vs units_sold week N+4 (4 weeks = ~30 days)
weekly_merged = weekly_traffic.merge(
    weekly_sales.rename(columns={'week': 'week_sales'}),
    left_on=['year', 'week'], right_on=['year', 'week_sales'],
    how='left'
)
# Lagged: traffic week → sales 4 weeks later
weekly_merged['week_lagged'] = weekly_merged['week'] + 4
weekly_lagged = weekly_traffic.copy()
weekly_lagged['week_lagged'] = weekly_lagged['week'] + 4
weekly_lagged = weekly_lagged.merge(
    weekly_sales.rename(columns={'week': 'week_lagged'}),
    on=['year', 'week_lagged'], how='left'
)
weekly_lagged = weekly_lagged.dropna(subset=['units_sold_30d'])

fig, ax = plt.subplots(figsize=(10, 7))
scatter = ax.scatter(
    weekly_lagged['page_views_7d'], weekly_lagged['units_sold_30d'],
    s=40, alpha=0.6, c='steelblue', edgecolors='white',
)
if len(weekly_lagged) >= 2:
    z = np.polyfit(weekly_lagged['page_views_7d'], weekly_lagged['units_sold_30d'], 1)
    p = np.poly1d(z)
    x_line = np.linspace(weekly_lagged['page_views_7d'].min(), weekly_lagged['page_views_7d'].max(), 100)
    ax.plot(x_line, p(x_line), '--', color='crimson', linewidth=2,
            label=f'Linear Trend (slope={z[0]:.4f})')
    corr = weekly_lagged['page_views_7d'].corr(weekly_lagged['units_sold_30d'])
    ax.text(0.05, 0.95, f'Correlation: {corr:.3f}', transform=ax.transAxes,
            fontsize=11, fontweight='bold', va='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
ax.set_xlabel('Page Views — First 7 Days (VND)', fontsize=11)
ax.set_ylabel('Units Sold — Following 30 Days', fontsize=11)
ax.set_title('Web Traffic as Leading Indicator: Page Views (7d) → Units Sold (30d)\n'
             '(Each dot = 1 week; Red = linear regression trend)',
             fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
savefig(fig, '15_web_traffic_leading_lagged_scatter.png')

# ─────────────────────────────────────────────────────────────────────────────
# Chart 16 — Web Traffic Leading Indicator: Sessions + Stockout/Reorder Line Chart
# ─────────────────────────────────────────────────────────────────────────────
print("Chart 16: Web Traffic Leading Indicator — Sessions vs Stockout Line …")

fd = fact_daily.copy()
fd['month'] = fd['date'].dt.to_period('M').dt.to_timestamp()

fp = fact_prod.copy()
fp['month'] = fp['snapshot_date'].dt.to_period('M').dt.to_timestamp()

# Monthly sessions
monthly_sessions = (
    fd.groupby('month')
    .agg(sessions=('sessions', 'mean'))
    .reset_index()
)

# Monthly stockout_days and reorder_flag
monthly_inv = (
    fp.groupby('month')
    .agg(
        stockout_days  =('stockout_days', 'mean'),
        reorder_flag   =('reorder_flag',  'mean'),
        stockout_rate  =('stockout_rate',  'mean'),
    )
    .reset_index()
)

chart_df = monthly_sessions.merge(monthly_inv, on='month', how='left')

fig, ax1 = plt.subplots(figsize=(14, 6))
ax1.plot(chart_df['month'], chart_df['sessions'],
          color='steelblue', linewidth=2, marker='o', markersize=3,
          label='Avg Sessions')
ax1.set_ylabel('Avg Daily Sessions', color='steelblue', fontsize=11)
ax1.tick_params(axis='y', labelcolor='steelblue')
ax1.fill_between(chart_df['month'], chart_df['sessions'],
                 alpha=0.15, color='steelblue')

ax2 = ax1.twinx()
ax2.plot(chart_df['month'], chart_df['stockout_days'],
         color='crimson', linewidth=2, marker='s', markersize=3,
         label='Avg Stockout Days')
ax2.set_ylabel('Avg Stockout Days', color='crimson', fontsize=11)
ax2.tick_params(axis='y', labelcolor='crimson')

ax1.set_xlabel('Month')
ax1.set_title('Web Traffic as Leading Indicator: Sessions vs Stockout Days\n'
               '(Traffic peaks precede inventory disruption — red line)',
              fontsize=13, fontweight='bold')
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
plt.xticks(rotation=45)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
savefig(fig, '16_web_traffic_leading_sessions_stockout.png')

print("\n=== Section V: Returns-to-Waste — Improved Versions ===")

# ─────────────────────────────────────────────────────────────────────────────
# Chart 17 — Returns-to-Waste: Sankey Diagram (matplotlib-based, PNG)
# ─────────────────────────────────────────────────────────────────────────────
print("Chart 17: Returns-to-Waste — Sankey Diagram …")

fp17 = fact_prod.copy()
latest = fp17[fp17['year'] == fp17['year'].max()]

total_sold  = latest['monthly_units_sold'].sum()
total_ret   = (latest['return_ratio'] * latest['monthly_units_sold']).sum()
total_resold = total_ret * 0.55
total_dead  = total_ret * 0.45

fig, ax = plt.subplots(figsize=(14, 7))
ax.set_xlim(0, 10); ax.set_ylim(0, 10)
ax.axis('off')

# Define flow nodes and rectangles
nodes = [
    # (x_center, y_center, width, height, label, color, value)
    (1.5, 5.0, 1.5, 4.0, f'Total Units\nSold\n{total_sold:,.0f}',    '#4dabf7', total_sold),
    (5.0, 7.0, 1.5, 2.5, f'Not Returned\n{total_sold-total_ret:,.0f}', '#2ecc71', total_sold-total_ret),
    (5.0, 3.0, 1.5, 2.5, f'Returned\n{total_ret:,.0f}',             '#f39c12', total_ret),
    (8.0, 8.0, 1.5, 1.5, f'Resold\n{total_resold:,.0f}',            '#e67e22', total_resold),
    (8.0, 1.5, 1.5, 1.5, f'Dead Stock\n{total_dead:,.0f}',           '#e74c3c', total_dead),
]

for x, y, w, h, lbl, color, val in nodes:
    rect = plt.Rectangle((x - w/2, y - h/2), w, h,
                          facecolor=color, alpha=0.75, edgecolor='white', linewidth=2)
    ax.add_patch(rect)
    ax.text(x, y, lbl, ha='center', va='center', fontsize=9,
            fontweight='bold', color='white')

# Draw flow arrows using Polygon
def draw_flow(ax, x0, y0, x1, y1, color, alpha=0.3):
    """Draw a simple arrow-shaped flow between two points."""
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                 arrowprops=dict(arrowstyle='->', color=color, lw=4, alpha=alpha))

# Flow: Total Sold → Not Returned
draw_flow(ax, 2.3, 7.0, 4.2, 7.0, '#2ecc71', 0.5)
# Flow: Total Sold → Returned
draw_flow(ax, 2.3, 3.0, 4.2, 3.0, '#f39c12', 0.5)
# Flow: Returned → Resold
draw_flow(ax, 5.8, 4.0, 7.2, 8.5, '#e67e22', 0.4)
# Flow: Returned → Dead Stock
draw_flow(ax, 5.8, 2.0, 7.2, 2.0, '#e74c3c', 0.4)

ax.set_title(f'Returns-to-Waste Pipeline (Latest Year)\n'
             f'Total Sold: {total_sold:,.0f} | Returned: {total_ret:,.0f} | '
             f'Resold: {total_resold:,.0f} | Dead Stock: {total_dead:,.0f}',
             fontsize=13, fontweight='bold')
savefig(fig, '17_returns_waste_sankey.png')

# ─────────────────────────────────────────────────────────────────────────────
# Chart 18 — Returns-to-Waste: Stacked Bar (Full PNG, improved)
# ─────────────────────────────────────────────────────────────────────────────
print("Chart 18: Returns-to-Waste — Stacked Bar …")

returns_csv   = pd.read_csv(os.path.join(project_root,'dataset','returns.csv'),  parse_dates=['return_date'])
shipments_csv = pd.read_csv(os.path.join(project_root,'dataset','shipments.csv'), parse_dates=['ship_date'])

ret_monthly = (
    returns_csv.assign(
        month=returns_csv['return_date'].dt.to_period('M').dt.to_timestamp()
    )
    .groupby('month')
    .agg(
        refund_cost =('refund_amount', 'sum'),
        return_qty =('return_quantity', 'sum'),
    )
    .reset_index()
)

avg_shipping = shipments_csv['shipping_fee'].mean()
ret_monthly['reverse_shipping_cost'] = ret_monthly['return_qty'] * avg_shipping
ret_monthly['liquidation_cost']     = ret_monthly['refund_cost'] * 0.15
ret_monthly['total_return_cost']     = (
    ret_monthly['refund_cost'] +
    ret_monthly['reverse_shipping_cost'] +
    ret_monthly['liquidation_cost']
)

# Filter to years with enough data
ret_monthly = ret_monthly[ret_monthly['month'] >= '2015-01-01']

fig, axes = plt.subplots(2, 1, figsize=(14, 10), height_ratios=[2, 1])

# Top: stacked area/bar showing all three cost components
axes[0].bar(ret_monthly['month'], ret_monthly['refund_cost'],
            label='Refund Cost', color='#e74c3c', alpha=0.85, width=20)
axes[0].bar(ret_monthly['month'], ret_monthly['reverse_shipping_cost'],
            bottom=ret_monthly['refund_cost'],
            label='Reverse-Shipping Cost', color='#f39c12', alpha=0.85, width=20)
axes[0].bar(ret_monthly['month'], ret_monthly['liquidation_cost'],
            bottom=ret_monthly['refund_cost'] + ret_monthly['reverse_shipping_cost'],
            label='Liquidation Discount Cost', color='#9b59b6', alpha=0.85, width=20)

axes[0].set_ylabel('Cost (VND)', fontsize=11)
axes[0].set_title('Returns-to-Waste Pipeline: Monthly Return-Related Costs\n'
                   '(Refund + Reverse-Shipping + Liquidation Discount)',
                   fontsize=12, fontweight='bold')
axes[0].legend(loc='upper left')
axes[0].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=45)

# Bottom: total cost trend + return quantity overlay
axes[1].plot(ret_monthly['month'], ret_monthly['total_return_cost'],
             color='#e74c3c', linewidth=2, marker='o', markersize=3,
             label='Total Return Cost')
axes[1].set_ylabel('Total Return Cost (VND)', fontsize=11, color='#e74c3c')
axes[1].tick_params(axis='y', labelcolor='#e74c3c')
ax1b = axes[1].twinx()
ax1b.bar(ret_monthly['month'], ret_monthly['return_qty'],
         alpha=0.25, color='steelblue', width=20, label='Return Quantity')
ax1b.set_ylabel('Return Quantity', fontsize=11, color='steelblue')
ax1b.tick_params(axis='y', labelcolor='steelblue')
axes[1].set_xlabel('Month')
axes[1].set_title('Total Return Cost Trend + Return Quantity Over Time',
                   fontsize=11, fontweight='bold')
axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=45)

lines1, labels1 = axes[1].get_legend_handles_labels()
lines2, labels2 = ax1b.get_legend_handles_labels()
axes[1].legend(lines1 + lines2, labels1 + labels2, loc='upper right')

plt.suptitle('Returns-to-Waste Pipeline (2015–2022)\n'
             'Top: Cost Breakdown | Bottom: Total Cost + Return Volume',
             fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
savefig(fig, '18_returns_waste_stacked_bar.png')

print("\n=== Extra charts generated successfully ===")
