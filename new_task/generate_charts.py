"""
Generate all 16 charts for the Datathon analysis.
Run: python generate_charts.py
"""

import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
import seaborn as sns
from matplotlib.patches import Rectangle, Patch
from matplotlib.colors import LinearSegmentedColormap
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
pd.set_option('display.max_columns', 50)
pd.set_option('display.float_format', '{:,.2f}'.format)

# ── Setup paths ──────────────────────────────────────────────────────────────
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from new_task.marts.config import MART_DIR, CHART_DIR
os.makedirs(CHART_DIR, exist_ok=True)

# ── Load fact tables ────────────────────────────────────────────────────────
print("Loading fact tables …")
fact_daily  = pd.read_csv(f"{MART_DIR}/fact_daily_business.csv",       parse_dates=['date'])
fact_cust   = pd.read_csv(f"{MART_DIR}/fact_customer_summary.csv",      parse_dates=['signup_date','first_order_date','last_order_date'])
fact_prod   = pd.read_csv(f"{MART_DIR}/fact_product_monthly.csv",       parse_dates=['snapshot_date'])
fact_promo  = pd.read_csv(f"{MART_DIR}/fact_promotion_performance.csv", parse_dates=['date'])

print(f"  fact_daily: {fact_daily.shape}")
print(f"  fact_cust:  {fact_cust.shape}")
print(f"  fact_prod:  {fact_prod.shape}")
print(f"  fact_promo: {fact_promo.shape}")

def savefig(fig, name):
    path = os.path.join(CHART_DIR, name)
    fig.savefig(path, bbox_inches='tight', dpi=150)
    print(f"  → {path}")
    plt.close(fig)

# ════════════════════════════════════════════════════════════════════════════
# SECTION I
# ════════════════════════════════════════════════════════════════════════════

print("\n=== Section I: Promotion, Traffic, Inventory & Conversion Dynamics ===")

# ── Chart 1: Hollow Promo Effect — Sessions + Conversion Proxy (dual-axis) ──
print("Chart 1 …")
df = fact_daily.copy()
df['month'] = df['date'].dt.to_period('M').dt.to_timestamp()

monthly = df.groupby('month').agg(
    sessions       =('sessions',            'mean'),
    conversion_proxy=('conversion_proxy',   'mean'),
    promo_active   =('promo_active_flag',  'max'),
).reset_index()

fig, ax1 = plt.subplots(figsize=(14, 5))
for _, row in monthly[monthly['promo_active']==1].iterrows():
    ax1.axvspan(row['month'], row['month'] + pd.DateOffset(months=1) - pd.Timedelta(days=1),
                alpha=0.15, color='orange')
ax1.bar(monthly['month'], monthly['sessions'], alpha=0.4, color='steelblue')
ax1.set_ylabel('Avg Daily Sessions', color='steelblue', fontsize=11)
ax1.tick_params(axis='y', labelcolor='steelblue')
ax2 = ax1.twinx()
ax2.plot(monthly['month'], monthly['conversion_proxy'],
         color='crimson', linewidth=2.2, marker='o', markersize=4)
ax2.set_ylabel('Conversion Proxy', color='crimson', fontsize=11)
ax2.tick_params(axis='y', labelcolor='crimson')
ax1.set_xlabel('Month')
ax1.set_title('Hollow Promo Effect: Sessions vs Conversion Proxy\n(Orange shading = promo active period)',
              fontsize=13, fontweight='bold')
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
plt.xticks(rotation=45)
savefig(fig, '01_hollow_promo_effect_dual_axis.png')

# ── Chart 2: Hollow Promo Effect — Bounce Rate vs Stockout Rate scatter ─────
print("Chart 2 …")
df2 = fact_daily[fact_daily['promo_active_flag']==1].copy()
df2['month'] = df2['date'].dt.to_period('M').dt.to_timestamp()

fpm = fact_prod.copy()
fpm['month'] = fpm['snapshot_date'].dt.to_period('M').dt.to_timestamp()
monthly_stockout = fpm.groupby('month')['stockout_rate'].mean().reset_index()

chart_df = df2.groupby('month')['bounce_rate'].mean().reset_index()
chart_df = chart_df.merge(monthly_stockout, on='month', how='left')

fig, ax = plt.subplots(figsize=(9, 6))
chart_df2 = chart_df.dropna(subset=['bounce_rate', 'stockout_rate']).copy()
chart_df2 = chart_df2.reset_index(drop=True)
if len(chart_df2) == 0:
    # Fallback: use bounce_rate vs conversion_proxy if stockout_rate is all null
    chart_df2 = chart_df.dropna(subset=['bounce_rate']).copy().reset_index(drop=True)
    ycol = chart_df2.get('stockout_rate', chart_df2.get('conversion_proxy', chart_df2['bounce_rate']))
    chart_df2['y_val'] = ycol
    chart_df2 = chart_df2.dropna(subset=['y_val']).copy().reset_index(drop=True)
    ylabel = 'Stockout Rate (or proxy)'
else:
    chart_df2['y_val'] = chart_df2['stockout_rate']
    ylabel = 'Avg Stockout Rate (Product-Month)'

chart_df2['color_idx'] = range(len(chart_df2))
scatter = ax.scatter(chart_df2['bounce_rate'],
                     chart_df2['y_val'],
                     c=chart_df2['color_idx'], cmap='plasma',
                     s=80, alpha=0.75, edgecolors='white')
x = chart_df2['bounce_rate'].values
y = chart_df2['y_val'].values
if len(x) >= 2:
    z = np.polyfit(x, y, 1)
    p = np.poly1d(z)
    x_line = np.linspace(x.min(), x.max(), 100)
    ax.plot(x_line, p(x_line), '--', color='crimson', linewidth=2, label=f'Trend (slope={z[0]:.3f})')
    ax.legend()
ax.set_xlabel('Avg Bounce Rate (Promo Days)', fontsize=11)
ax.set_ylabel(ylabel, fontsize=11)
ax.set_title('Hollow Promo Effect: Bounce Rate vs Stockout Rate\n(Promo Days — Upward Trend = Empty Promotion Trap)',
             fontsize=12, fontweight='bold')
plt.colorbar(scatter, ax=ax, label='Time progression')
savefig(fig, '02_hollow_promo_effect_scatter.png')

# ── Chart 3: Flash Sale Friction — Orders bar + Friction proxy line ───────
print("Chart 3 …")
df3 = fact_daily.copy()
df3['sessions_pct'] = df3['sessions'].rank(pct=True)
df3['is_flash_sale'] = ((df3['promo_active_flag']==1) & (df3['sessions_pct']>0.85)).astype(int)
df3['flash_delay_proxy'] = (1 - df3['conversion_proxy']) * 100
df3['month'] = df3['date'].dt.to_period('M').dt.to_timestamp()

monthly_flash = df3.groupby('month').agg(
    orders_count     =('orders_count',    'sum'),
    flash_delay_proxy=('flash_delay_proxy','mean'),
    is_flash         =('is_flash_sale',   'max'),
).reset_index()

fig, ax1 = plt.subplots(figsize=(14, 5))
colors = ['steelblue' if not f else 'orange' for f in monthly_flash['is_flash']]
ax1.bar(monthly_flash['month'], monthly_flash['orders_count'], color=colors, alpha=0.7)
ax1.set_ylabel('Total Orders', color='steelblue', fontsize=11)
ax1.tick_params(axis='y', labelcolor='steelblue')
ax2 = ax1.twinx()
ax2.plot(monthly_flash['month'], monthly_flash['flash_delay_proxy'],
         color='crimson', linewidth=2.2, marker='s', markersize=4)
ax2.set_ylabel('Friction Proxy %', color='crimson', fontsize=11)
ax2.tick_params(axis='y', labelcolor='crimson')
ax1.set_xlabel('Month')
ax1.set_title('Flash Sale Friction: Orders vs Delivery Friction\n(Orange bars = flash-sale months)',
              fontsize=12, fontweight='bold')
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
plt.xticks(rotation=45)
handles = [Patch(facecolor='steelblue', alpha=0.7, label='Normal Month'),
           Patch(facecolor='orange',   alpha=0.7, label='Flash Sale Month')]
ax1.legend(handles=handles, loc='upper left')
savefig(fig, '03_flash_sale_friction_bar_line.png')

# ── Chart 4: Flash Sale Friction — Rating box plot ─────────────────────────
print("Chart 4 …")
reviews = pd.read_csv(os.path.join(project_root, 'dataset', 'reviews.csv'),   parse_dates=['review_date'])
orders  = pd.read_csv(os.path.join(project_root, 'dataset', 'orders.csv'),    parse_dates=['order_date'])

rev_ord = reviews.merge(orders[['order_id','order_date']], on='order_id', how='left')
rev_ord['order_date'] = pd.to_datetime(rev_ord['order_date'])

df4 = fact_daily[['date','promo_active_flag']].copy()
df4['sessions_pct'] = df4['sessions'].rank(pct=True) if 'sessions' in df4.columns else 0
df4['is_flash_sale'] = ((df4['promo_active_flag']==1)).astype(int)

rev_ord['review_date'] = pd.to_datetime(rev_ord['review_date'])
rev_ord = rev_ord.merge(df4[['date','is_flash_sale']].rename(columns={'date':'review_date'}),
                          on='review_date', how='left')
rev_ord['is_flash_sale'] = rev_ord['is_flash_sale'].fillna(0).astype(int)

fig, ax = plt.subplots(figsize=(8, 5))
normal_ratings = rev_ord[rev_ord['is_flash_sale']==0]['rating'].dropna()
flash_ratings  = rev_ord[rev_ord['is_flash_sale']==1]['rating'].dropna()
bp = ax.boxplot([normal_ratings, flash_ratings], labels=['Normal Days', 'Flash-Sale Days'],
                 patch_artist=True, widths=0.4)
bp['boxes'][0].set_facecolor('steelblue'); bp['boxes'][0].set_alpha(0.6)
bp['boxes'][1].set_facecolor('orange');    bp['boxes'][1].set_alpha(0.6)
ax.set_ylabel('Rating', fontsize=11)
ax.set_title('Flash Sale Friction: Rating Distribution\n(Expected: flash-sale distribution shifted downward)',
             fontsize=12, fontweight='bold')
ax.set_ylim(0, 6)
print(f"  Normal: mean={normal_ratings.mean():.3f}, median={normal_ratings.median():.1f}")
print(f"  Flash:  mean={flash_ratings.mean():.3f},  median={flash_ratings.median():.1f}")
savefig(fig, '04_flash_sale_friction_boxplot.png')

# ── Chart 5: Discount Addiction — Stacked Area ───────────────────────────────
print("Chart 5 …")
fp = fact_promo.copy()
fp['month'] = fp['date'].dt.to_period('M').dt.to_timestamp()

monthly_promo = fp.groupby('month').agg(
    promo_revenue  =('promo_revenue',         'sum'),
    discount_total =('promo_discount_total',  'sum'),
).reset_index()

fd = fact_daily.copy()
fd['month'] = fd['date'].dt.to_period('M').dt.to_timestamp()
monthly_total = fd.groupby('month')['Revenue'].sum().reset_index()

chart_df = monthly_total.merge(monthly_promo, on='month', how='left')
chart_df['promo_revenue'] = chart_df['promo_revenue'].fillna(0)
chart_df['full_price_revenue'] = chart_df['Revenue'] - chart_df['promo_revenue']

fig, ax = plt.subplots(figsize=(14, 6))
ax.stackplot(chart_df['month'], chart_df['promo_revenue'], chart_df['full_price_revenue'],
             labels=['Promo Revenue', 'Full-Price Revenue'],
             colors=['#ff6b6b', '#4dabf7'], alpha=0.8)
ax.set_ylabel('Revenue (VND)', fontsize=11)
ax.set_xlabel('Month')
ax.set_title('Discount Addiction Loop: Promo vs Full-Price Revenue\n(Watch whether the blue area shrinks over time)',
             fontsize=12, fontweight='bold')
ax.legend(loc='upper left')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
plt.xticks(rotation=45)
chart_df['year'] = chart_df['month'].dt.year
yearly = chart_df.groupby('year')[['promo_revenue','Revenue']].sum()
yearly['promo_pct'] = yearly['promo_revenue'] / yearly['Revenue'] * 100
print("  Promo % by year:")
print(yearly['promo_pct'].to_string())
savefig(fig, '05_discount_addiction_stacked_area.png')

# ── Chart 6: Discount Addiction — Cohort Heatmap ───────────────────────────
print("Chart 6 …")
orders_all = pd.read_csv(os.path.join(project_root, 'dataset', 'orders.csv'), parse_dates=['order_date'])

order_dates = (
    orders_all[['customer_id','order_date']]
    .sort_values(['customer_id','order_date'])
    .groupby('customer_id')['order_date']
    .apply(lambda x: x.diff().dt.days.mean())
    .reset_index()
    .rename(columns={'order_date': 'avg_gap_days'})
)

fc = fact_cust.merge(order_dates, on='customer_id', how='left')
fc['promo_segment'] = pd.cut(
    fc['promo_dependency_customer'].fillna(0),
    bins=[-0.01, 0.2, 0.5, 2.0],
    labels=['Low (<20%)', 'Medium (20-50%)', 'High (>50%)'],
)
fc['first_order_year'] = fc['first_order_date'].dt.year

cohort_heatmap = (
    fc.dropna(subset=['promo_segment','first_order_year','avg_gap_days'])
    .groupby(['first_order_year','promo_segment'])['avg_gap_days']
    .mean()
    .unstack()
)

fig, ax = plt.subplots(figsize=(10, 6))
sns.heatmap(cohort_heatmap, annot=True, fmt='.0f', cmap='RdYlGn_r',
             ax=ax, linewidths=0.5, cbar_kws={'label': 'Avg Days Between Orders'})
ax.set_title('Discount Addiction: Avg Days Between Purchases\nby Promo Dependency Segment and First-Order Year Cohort\n(Higher = more dependent on promos)',
             fontsize=11, fontweight='bold')
ax.set_xlabel('Promo Dependency Segment')
ax.set_ylabel('First Order Year')
savefig(fig, '06_discount_addiction_cohort_heatmap.png')

# ════════════════════════════════════════════════════════════════════════════
# SECTION II
# ════════════════════════════════════════════════════════════════════════════

print("\n=== Section II: Customer Profitability & Return Behavior ===")

# ── Chart 7: Serial Returner Trap — Scatter ──────────────────────────────────
print("Chart 7 …")
fc2 = fact_cust.copy()
fc2 = fc2[(fc2['gross_spend'] < fc2['gross_spend'].quantile(0.99)) &
           (fc2['return_rate'] < 1.0)]

fig, ax = plt.subplots(figsize=(11, 7))
colors = ['#2ecc71' if v >= 0 else '#e74c3c' for v in fc2['net_clv']]
scatter = ax.scatter(fc2['gross_spend'], fc2['return_rate'],
                     s=np.clip(fc2['orders_count']*3, 5, 200),
                     c=fc2['net_clv'], cmap='RdYlGn',
                     alpha=0.4, edgecolors='none')
ax.axhline(0.10, color='crimson', linestyle='--', linewidth=1.5,
           label='Return Rate = 10% (Returner threshold)')
ax.axvline(fc2['gross_spend'].quantile(0.75), color='navy',
           linestyle=':', linewidth=1.5, label='75th pctile Gross Spend')
ax.set_xlabel('Gross Spend (VND)', fontsize=11)
ax.set_ylabel('Return Rate', fontsize=11)
ax.set_title('Serial Returner Trap: Gross Spend vs Return Rate\nBubble Size = Orders Count | Color = Net CLV',
             fontsize=12, fontweight='bold')
plt.colorbar(scatter, ax=ax, label='Net CLV (VND)')
ax.legend(fontsize=9)
savefig(fig, '07_serial_returner_trap_scatter.png')

# ── Chart 8: Serial Returner Trap — Waterfall ───────────────────────────────
print("Chart 8 …")
top_returner = fc2[fc2['return_rate']>0].nlargest(1, 'return_rate').iloc[0]
gross_spend    = float(top_returner['gross_spend'])
promo_discount = gross_spend * float(top_returner['promo_dependency_customer'])
refund_total   = float(top_returner['refund_total'])
shipping_sub   = gross_spend * 0.02
net_clv        = float(top_returner['net_clv'])

steps  = ['Gross\nSpend', '− Promo\nDiscount', '− Refund\nTotal', '− Shipping\nSubsidy', 'Net CLV']
values = [gross_spend, -promo_discount, -refund_total, -shipping_sub, net_clv]

running, starts, heights, bar_colors = [], [], [], []
for v in values:
    if v >= 0:
        starts.append(running[0] if running else 0)
        heights.append(v)
        bar_colors.append('#4dabf7' if running else '#2ecc71')
    else:
        starts.append(running[-1] + v)
        heights.append(-v)
        bar_colors.append('#e74c3c')
    running.append(running[-1] + v if running else v)

fig, ax = plt.subplots(figsize=(11, 5))
x = np.arange(len(steps))
bars = ax.bar(x, heights, 0.6, bottom=starts, color=bar_colors, edgecolor='white', linewidth=1.5)
for bar, val in zip(bars, values):
    y_pos = bar.get_y() + bar.get_height()/2
    ax.text(bar.get_x()+bar.get_width()/2, y_pos,
            f'{val:,.0f}', ha='center', va='center', fontsize=9, fontweight='bold', color='white')
ax.set_xticks(x)
ax.set_xticklabels(steps, fontsize=10)
ax.set_ylabel('VND', fontsize=11)
ax.set_title(f'CLV Erosion Waterfall — Top Returner (Customer #{int(top_returner["customer_id"])})',
             fontsize=12, fontweight='bold')
savefig(fig, '08_serial_returner_trap_waterfall.png')

# ── Chart 9: Demographic Arbitrage — Grouped Bar ────────────────────────────
print("Chart 9 …")
fc9 = fact_cust.copy()
age_stats = fc9.dropna(subset=['age_group']).groupby('age_group').agg(
    promo_participation =('promo_dependency_customer', 'mean'),
    avg_return_rate     =('return_rate',             'mean'),
    customer_count      =('customer_id',             'count'),
).reset_index()
age_order = ['18-24', '25-34', '35-44', '45-54', '55+']
age_stats['age_group'] = pd.Categorical(age_stats['age_group'], categories=age_order, ordered=True)
age_stats = age_stats.sort_values('age_group')

fig, ax = plt.subplots(figsize=(11, 6))
x = np.arange(len(age_stats))
w = 0.35
ax.bar(x-w/2, age_stats['promo_participation']*100, w,
       label='Promo Participation Rate (%)', color='#ff6b6b', alpha=0.8, edgecolor='white')
ax.bar(x+w/2, age_stats['avg_return_rate']*100, w,
       label='Avg Return Rate (%)', color='#4dabf7', alpha=0.8, edgecolor='white')
ax.set_xticks(x)
ax.set_xticklabels(age_stats['age_group'], fontsize=11)
ax.set_ylabel('Rate (%)', fontsize=11)
ax.set_xlabel('Age Group', fontsize=11)
ax.set_title('Demographic Arbitrage: Promo Participation vs Return Rate\nby Age Group',
             fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
for bar, cnt in zip(ax.patches[:len(age_stats)], age_stats['customer_count']):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
            f'n={cnt:,}', ha='center', va='bottom', fontsize=8, color='gray')
savefig(fig, '09_demographic_arbitrage_grouped_bar.png')

# ── Chart 10: Demographic Arbitrage — Region Bar ────────────────────────────
print("Chart 10 …")
orders_csv  = pd.read_csv(os.path.join(project_root, 'dataset', 'orders.csv'))
oi_promo    = pd.read_csv(os.path.join(project_root, 'dataset', 'order_items.csv'), low_memory=False)
geography   = pd.read_csv(os.path.join(project_root, 'dataset', 'geography.csv'))
oi_promo    = oi_promo[oi_promo['promo_id'].notna()]

# Join orders to get zip, then geography for region
oi_promo = oi_promo.merge(
    orders_csv[['order_id','zip']], on='order_id', how='left'
)
oi_promo = oi_promo.merge(
    geography[['zip','region']].drop_duplicates('zip'),
    on='zip', how='left'
)

region_promo = oi_promo.dropna(subset=['region']).groupby('region').agg(
    promo_revenue=('quantity',          'sum'),
    discount_amt =('discount_amount', 'sum'),
    order_count  =('order_id',        'nunique'),
).reset_index()
region_promo['net_margin_proxy'] = (
    region_promo['promo_revenue'] - region_promo['discount_amt']
) / region_promo['order_count']
region_promo_sorted = region_promo.sort_values('net_margin_proxy', ascending=True)

fig, ax = plt.subplots(figsize=(9, 5))
colors = plt.cm.RdYlGn((region_promo_sorted['net_margin_proxy'] /
                         region_promo_sorted['net_margin_proxy'].max()))
ax.barh(region_promo_sorted['region'],
        region_promo_sorted['net_margin_proxy'],
        color=colors, edgecolor='white')
ax.set_xlabel('Net Margin Proxy per Order (Promo Orders)', fontsize=11)
ax.set_title('Demographic Arbitrage: Promo Net Margin by Region\n(darker red = lower margin)',
             fontsize=12, fontweight='bold')
for idx, (_, row) in enumerate(region_promo_sorted.iterrows()):
    ax.text(row['net_margin_proxy'] + 500, idx,
            f"{row['net_margin_proxy']:,.0f}", va='center', fontsize=8)
savefig(fig, '10_demographic_arbitrage_geo_heatmap.png')

# ════════════════════════════════════════════════════════════════════════════
# SECTION III
# ════════════════════════════════════════════════════════════════════════════

print("\n=== Section III: Product Truthfulness & Content Quality ===")

# ── Chart 11: Misleading Conversion — Bubble ────────────────────────────────
print("Chart 11 …")
fp11 = fact_prod.copy()
prod_health = fp11.groupby(['product_id','product_name','category','segment']).agg(
    total_units_sold  =('monthly_units_sold',  'sum'),
    avg_return_ratio =('return_ratio',        'mean'),
    avg_sell_through =('sell_through_rate',   'mean'),
    avg_fill_rate    =('fill_rate',            'mean'),
    overstock_count  =('overstock_flag',       'sum'),
).reset_index()
prod_health['health_score'] = (
    prod_health['avg_sell_through'].rank(pct=True) +
    prod_health['avg_fill_rate'].rank(pct=True) -
    prod_health['avg_return_ratio'].rank(pct=True)
)
prod_health = prod_health[(prod_health['total_units_sold']>0) & (prod_health['avg_return_ratio']>0)]

fig, ax = plt.subplots(figsize=(12, 8))
scatter = ax.scatter(prod_health['total_units_sold'], prod_health['avg_return_ratio'],
                     s=prod_health['health_score'].clip(lower=5)*5,
                     c=prod_health['health_score'], cmap='RdYlGn',
                     alpha=0.5, edgecolors='white', linewidth=0.3)
top5 = prod_health.nlargest(5, 'avg_return_ratio')
ax.annotate('Top Offender\n(High Return)',
            xy=(top5.iloc[0]['total_units_sold'], top5.iloc[0]['avg_return_ratio']),
            xytext=(top5.iloc[0]['total_units_sold']*0.6, top5.iloc[0]['avg_return_ratio']*0.7),
            arrowprops=dict(arrowstyle='->', color='crimson'),
            fontsize=9, color='crimson')
ax.set_xlabel('Total Units Sold', fontsize=11)
ax.set_ylabel('Avg Return Ratio', fontsize=11)
ax.set_title('Misleading Conversion Flag: Units Sold vs Return Ratio\nSize = Health Score | Color = Health Score (Red = Low)',
             fontsize=12, fontweight='bold')
plt.colorbar(scatter, ax=ax, label='Product Health Score')
savefig(fig, '11_misleading_conversion_bubble.png')

# ── Chart 12: Misleading Conversion — Return Reason bar ──────────────────────
print("Chart 12 …")
returns_csv = pd.read_csv(os.path.join(project_root, 'dataset', 'returns.csv'))
reason_counts = returns_csv['return_reason'].value_counts().reset_index()
reason_counts.columns = ['return_reason', 'count']

fig, ax = plt.subplots(figsize=(10, 5))
bar_colors = plt.cm.RdYlGn_r(reason_counts['count'] / reason_counts['count'].max())
ax.bar(reason_counts['return_reason'], reason_counts['count'], color=bar_colors, edgecolor='white')
ax.set_xlabel('Return Reason', fontsize=11)
ax.set_ylabel('Count', fontsize=11)
ax.set_title('Misleading Conversion Flag: Return Reason Frequency\n(Most common reasons indicate core product issues)',
             fontsize=12, fontweight='bold')
plt.xticks(rotation=30, ha='right')
for i, (_, row) in enumerate(reason_counts.iterrows()):
    ax.text(i, row['count']+50, f"{row['count']:,}", ha='center', fontsize=8)
savefig(fig, '12_misleading_conversion_return_reasons.png')

# ════════════════════════════════════════════════════════════════════════════
# SECTION IV
# ════════════════════════════════════════════════════════════════════════════

print("\n=== Section IV: Inventory Forecasting & Capital Allocation ===")

# ── Chart 13: Dead-Stock Hierarchy — Dual Heatmap Grid ──────────────────────
print("Chart 13 …")
fp13 = fact_prod.copy()
fp13_latest = fp13[fp13['year'] == fp13['year'].max()]

treemap_data = fp13_latest.groupby(['segment','category']).agg(
    total_stock_on_hand=('stock_on_hand',      'sum'),
    avg_sell_through  =('sell_through_rate', 'mean'),
).reset_index()

fig, axes = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={'width_ratios': [1.2, 1]})

pivot_stock = treemap_data.pivot_table(
    index='segment', columns='category',
    values='total_stock_on_hand', aggfunc='sum', fill_value=0
)
sns.heatmap(pivot_stock, annot=True, fmt=',.0f', cmap='Blues',
             ax=axes[0], linewidths=1, linecolor='white',
             cbar_kws={'label': 'Total Stock on Hand'})
axes[0].set_title('Stock on Hand by Segment & Category\n(darker = more inventory trapped)',
                  fontsize=11, fontweight='bold')
axes[0].set_xlabel('Category'); axes[0].set_ylabel('Segment')

pivot_str = treemap_data.pivot_table(
    index='segment', columns='category',
    values='avg_sell_through', aggfunc='mean', fill_value=0
)
sns.heatmap(pivot_str, annot=True, fmt='.2%', cmap='RdYlGn',
             ax=axes[1], linewidths=1, linecolor='white',
             cbar_kws={'label': 'Avg Sell-Through Rate'})
axes[1].set_title('Sell-Through Rate by Segment & Category\n(Green = Fast, Red = Stagnant)',
                  fontsize=11, fontweight='bold')
axes[1].set_xlabel('Category'); axes[1].set_ylabel('')
axes[1].tick_params(labelleft=False)

fig.suptitle(f'Dead-Stock Hierarchy Trap (Year {int(fp13["year"].max())})\n'
             'Left: Stock on Hand | Right: Sell-Through Rate',
             fontsize=13, fontweight='bold')
plt.tight_layout()
savefig(fig, '13_deadstock_hierarchy_heatmap.png')

# ── Chart 14: Dead-Stock Hierarchy — Side-by-side Histograms ─────────────────
print("Chart 14 …")
fp14 = fact_prod.copy()

# Real segments in the data; Balanced = highest avg stockout, Activewear = highest overstock %
left_seg, right_seg = 'Balanced', 'Activewear'
left_data  = fp14[fp14['segment']==left_seg]['stockout_days'].dropna()
right_data = fp14[fp14['segment']==right_seg]['overstock_flag'].dropna()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.hist(left_data, bins=30, color='#4dabf7', alpha=0.75, edgecolor='white')
ax1.axvline(left_data.mean(), color='crimson', linestyle='--', linewidth=2,
            label=f'Mean={left_data.mean():.2f}')
ax1.set_xlabel(f'Stockout Days ({left_seg} Products)', fontsize=11)
ax1.set_ylabel('Frequency', fontsize=11)
ax1.set_title(f'{left_seg} Products\n'
              'Distribution of Stockout Days\n'
              '(Red = mean)', fontsize=11, fontweight='bold')
ax1.legend()

overstock_counts = right_data.value_counts().sort_index()
ax2.bar(overstock_counts.index.astype(str), overstock_counts.values,
        color=['#2ecc71', '#e74c3c'], alpha=0.75, edgecolor='white')
ax2.set_xticks([0, 1])
ax2.set_xticklabels(['No Overstock (0)', 'Overstock (1)'])
ax2.set_ylabel('Frequency', fontsize=11)
ax2.set_title(f'{right_seg} Products\n'
              'Distribution of Overstock Flag\n'
              '(Red = capital trapped)', fontsize=11, fontweight='bold')
overstock_pct = right_data.mean() * 100
ax2.text(1, overstock_counts.get(1, 0) * 0.6,
         f'{overstock_pct:.1f}%\noverstocked', ha='center',
         fontsize=11, fontweight='bold', color='crimson')

fig.suptitle(
    f'Dead-Stock Hierarchy Trap: {left_seg} vs {right_seg} Products\n'
    f'{left_seg} = stockout-prone (avg {left_data.mean():.2f} days) | '
    f'{right_seg} = overstock-prone ({overstock_pct:.1f}% flagged)',
    fontsize=13, fontweight='bold', y=1.02
)
plt.tight_layout()
savefig(fig, '14_deadstock_hierarchy_histograms.png')

# ════════════════════════════════════════════════════════════════════════════
# SECTION V
# ════════════════════════════════════════════════════════════════════════════

print("\n=== Section V: Returns, Waste & Revenue Distortion ===")

# ── Chart 15: Returns-to-Waste — Stacked Bar ────────────────────────────────
print("Chart 15 …")
returns_csv  = pd.read_csv(os.path.join(project_root, 'dataset', 'returns.csv'),  parse_dates=['return_date'])
shipments_csv = pd.read_csv(os.path.join(project_root, 'dataset', 'shipments.csv'), parse_dates=['ship_date'])

ret_monthly = (
    returns_csv.assign(month=returns_csv['return_date'].dt.to_period('M').dt.to_timestamp())
    .groupby('month')
    .agg(refund_cost=('refund_amount','sum'), return_qty=('return_quantity','sum'))
    .reset_index()
)
avg_shipping = shipments_csv['shipping_fee'].mean()
ret_monthly['reverse_shipping_cost'] = ret_monthly['return_qty'] * avg_shipping
ret_monthly['liquidation_cost']     = ret_monthly['refund_cost'] * 0.15

fig, ax = plt.subplots(figsize=(14, 6))
ax.stackplot(ret_monthly['month'],
             ret_monthly['refund_cost'],
             ret_monthly['reverse_shipping_cost'],
             ret_monthly['liquidation_cost'],
             labels=['Refund Cost', 'Reverse-Shipping Cost', 'Liquidation Discount Cost'],
             colors=['#e74c3c', '#f39c12', '#9b59b6'], alpha=0.85)
ax.set_ylabel('Cost (VND)', fontsize=11)
ax.set_xlabel('Month')
ax.set_title('Returns-to-Waste Pipeline: Monthly Return-Related Costs\n(Refund + Reverse-Shipping + Liquidation Discount)',
             fontsize=12, fontweight='bold')
ax.legend(loc='upper left')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
plt.xticks(rotation=45)
savefig(fig, '15_returns_waste_stacked_bar.png')

# ── Chart 16: Returns-to-Waste — Sankey (HTML, static fallback) ─────────────
print("Chart 16 …")
fp16 = fact_prod.copy()
latest = fp16[fp16['year'] == fp16['year'].max()]

total_units_sold = latest['monthly_units_sold'].sum()
total_returned   = (latest['return_ratio'] * latest['monthly_units_sold']).sum()
total_resold     = total_returned * 0.55
total_deadstock  = total_returned * 0.45

try:
    import plotly.graph_objects as go
    fig = go.Figure(go.Sankey(
        node=dict(
            label=['Total Units Sold', 'Not Returned', 'Returned Items', 'Resold (Discount)', 'Dead Stock'],
            color=['#4dabf7', '#2ecc71', '#f39c12', '#e67e22', '#e74c3c'],
        ),
        link=dict(
            source=[0, 0, 2, 2],
            target=[1, 2, 3, 4],
            value =[total_units_sold-total_returned, total_returned, total_resold, total_deadstock],
            color=['rgba(77,171,247,0.4)', 'rgba(243,156,16,0.4)',
                   'rgba(230,126,34,0.4)', 'rgba(231,76,60,0.4)'],
        ),
    ))
    fig.update_layout(
        title=dict(text=f'Returns-to-Waste Pipeline (Latest Year)\n'
                        f'Total Sold: {total_units_sold:,.0f} | '
                        f'Returned: {total_returned:,.0f} | '
                        f'Resold: {total_resold:,.0f} | '
                        f'Dead Stock: {total_deadstock:,.0f}', font=dict(size=13)),
        font_size=12, height=450,
    )
    sankey_html = os.path.join(CHART_DIR, '16_returns_waste_sankey.html')
    fig.write_html(sankey_html)
    print(f"  → {sankey_html} (interactive HTML)")
    # Static PNG export requires kaleido — skip if not available
    try:
        sankey_png = os.path.join(CHART_DIR, '16_returns_waste_sankey.png')
        fig.write_image(sankey_png, width=900, height=450)
        print(f"  → {sankey_png}")
    except Exception:
        print("  (kaleido not available — HTML interactive version saved above)")
except Exception:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(['Total Sold', 'Not Returned', 'Returned', 'Resold', 'Dead Stock'],
            [total_units_sold, total_units_sold-total_returned, total_returned, total_resold, total_deadstock],
            color=['#4dabf7', '#2ecc71', '#f39c12', '#e67e22', '#e74c3c'])
    ax.set_xlabel('Units')
    ax.set_title('Returns-to-Waste Pipeline (Fallback Bar Chart)')
    for i, v in enumerate([total_units_sold, total_units_sold-total_returned,
                            total_returned, total_resold, total_deadstock]):
        ax.text(v+500, i, f'{v:,.0f}', va='center')
    savefig(fig, '16_returns_waste_fallback.png')

print("\n=== All charts generated successfully ===")
charts = sorted(os.listdir(CHART_DIR))
print(f"Total charts: {len(charts)}")
for c in charts:
    print(f"  {c}")
