# Data Dictionary — Datathon 2026

---

## Master Tables (Reference Data)

### 1. `products.csv`
| Column | Type | Description |
|--------|------|-------------|
| `product_id` | int | Primary key |
| `product_name` | str | Product name |
| `category` | str | Product category |
| `segment` | str | Market segment (Premium, Performance, Activewear, Standard, etc.) |
| `size` | str | Size (S, M, L, XL) |
| `color` | str | Color label |
| `price` | float | Retail selling price |
| `cogs` | float | Cost of goods sold |

**Constraint:** `cogs < price` for every row.

---

### 2. `customers.csv`
| Column | Type | Description |
|--------|------|-------------|
| `customer_id` | int | Primary key |
| `zip` | int | Foreign key → `geography.zip` |
| `city` | str | Customer city |
| `signup_date` | date | Account registration date |
| `gender` | str | Gender (nullable) |
| `age_group` | str | Age bucket (nullable) |
| `acquisition_channel` | str | Marketing channel at signup (nullable) |

---

### 3. `promotions.csv`
| Column | Type | Description |
|--------|------|-------------|
| `promo_id` | str | Primary key |
| `promo_name` | str | Campaign name with year |
| `promo_type` | str | `percentage` or `fixed` discount |
| `discount_value` | float | Discount amount (value or %) |
| `start_date` | date | Campaign start |
| `end_date` | date | Campaign end |
| `applicable_category` | str | Category the promo applies to (null = all) |
| `promo_channel` | str | Distribution channel (nullable) |
| `stackable_flag` | int | 1 = can stack with other promos |
| `min_order_value` | float | Minimum order value to qualify (nullable) |

**Discount formulas:**
- `percentage`: `discount_amount = quantity × unit_price × (discount_value / 100)`
- `fixed`: `discount_amount = quantity × discount_value`

---

### 4. `geography.csv`
| Column | Type | Description |
|--------|------|-------------|
| `zip` | int | Primary key (postal code) |
| `city` | str | City name |
| `region` | str | Geographic region (East, Central, West) |
| `district` | str | District name |

---

## Transaction Tables

### 5. `orders.csv`
| Column | Type | Description |
|--------|------|-------------|
| `order_id` | int | Primary key |
| `order_date` | date | Date order was placed |
| `customer_id` | int | FK → `customers.customer_id` |
| `zip` | int | FK → `geography.zip` (delivery address) |
| `order_status` | str | Processing status |
| `payment_method` | str | Payment method used |
| `device_type` | str | Device used to place order |
| `order_source` | str | Marketing channel that led to the order |

---

### 6. `order_items.csv`
| Column | Type | Description |
|--------|------|-------------|
| `order_id` | int | FK → `orders.order_id` |
| `product_id` | int | FK → `products.product_id` |
| `quantity` | int | Units ordered |
| `unit_price` | float | Price per unit after promo (final price paid) |
| `discount_amount` | float | Total discount applied on this line |
| `promo_id` | str | FK → `promotions.promo_id` (nullable) |
| `promo_id_2` | str | FK → `promotions.promo_id` (nullable, second promo) |

**Revenue reconstruction:** `quantity × unit_price` per line.

---

### 7. `payments.csv`
| Column | Type | Description |
|--------|------|-------------|
| `order_id` | int | FK → `orders.order_id` (1:1 relationship) |
| `payment_method` | str | Payment method |
| `payment_value` | float | Total payment amount |
| `installments` | int | Number of installments (>= 1) |

---

### 8. `shipments.csv`
| Column | Type | Description |
|--------|------|-------------|
| `order_id` | int | FK → `orders.order_id` |
| `ship_date` | date | Date shipment was sent |
| `delivery_date` | date | Date delivered to customer |
| `shipping_fee` | float | Shipping fee charged (0 if free shipping) |

**Note:** Only exists for orders with status `shipped`, `delivered`, or `returned`.

---

### 9. `returns.csv`
| Column | Type | Description |
|--------|------|-------------|
| `return_id` | str | Primary key |
| `order_id` | int | FK → `orders.order_id` |
| `product_id` | int | FK → `products.product_id` |
| `return_date` | date | Date customer initiated return |
| `return_reason` | str | Reason for return |
| `return_quantity` | int | Number of units returned |
| `refund_amount` | float | Amount refunded to customer |

---

### 10. `reviews.csv`
| Column | Type | Description |
|--------|------|-------------|
| `review_id` | str | Primary key |
| `order_id` | int | FK → `orders.order_id` |
| `product_id` | int | FK → `products.product_id` |
| `customer_id` | int | FK → `customers.customer_id` |
| `review_date` | date | Date review was submitted |
| `rating` | int | Rating from 1 to 5 |
| `review_title` | str | Review title |

---

## Analytical Table

### 11. `sales.csv` ⚠️ Special Note
| Column | Type | Description |
|--------|------|-------------|
| `Date` | date | Calendar date |
| `Revenue` | float | Net daily Revenue (training target) |
| `COGS` | float | Net daily COGS (training target) |

**⚠️ CRITICAL:** `sales.csv` has **NO foreign keys**. It cannot be joined to `orders`, `geography`, `customers`, or any other table. It is a standalone analytical aggregation. Regional revenue must be reconstructed from transactional tables (`orders + order_items + geography`). Note: reconstruction from `fact_order_items` (sum of quantity × unit_price) matches `sales.csv` Revenue exactly (correlation = 1.0000, diff = 0.0%), so both sources are consistent.

**Training period:** 2012-07-04 → 2022-12-31

---

### 12. `sample_submission.csv` ⚠️ Source of Truth
| Column | Type | Description |
|--------|------|-------------|
| `Date` | date | Calendar date |
| `Revenue` | float | Placeholder (to predict) |
| `COGS` | float | Placeholder (to predict) |

**⚠️ CRITICAL:** This file defines the exact output schema. Always load it programmatically to determine the required column names, column order, and row count. **Do not hardcode the schema.**

**Test period:** 2023-01-01 → 2024-07-01

---

## Operational Tables

### 13. `inventory.csv`
| Column | Type | Description |
|--------|------|-------------|
| `snapshot_date` | date | End-of-month snapshot date |
| `product_id` | int | FK → `products.product_id` |
| `stock_on_hand` | int | Units in stock at month end |
| `units_received` | int | Units received during the month |
| `units_sold` | int | Units sold during the month |
| `stockout_days` | int | Days out of stock during the month |
| `days_of_supply` | float | Days current stock can meet demand |
| `fill_rate` | float | Proportion of orders fulfilled from stock |
| `stockout_flag` | int | 1 = stockout occurred this month |
| `overstock_flag` | int | 1 = inventory above optimal level |
| `reorder_flag` | int | 1 = reorder recommended |
| `sell_through_rate` | float | Units sold / total available |
| `product_name` | str | Product name |
| `category` | str | Product category |
| `segment` | str | Product segment |
| `year` | int | Year extracted from snapshot_date |
| `month` | int | Month extracted from snapshot_date |

**Note:** Monthly snapshots. When using as a daily feature, always shift by 1 month to avoid leakage.

---

### 14. `web_traffic.csv`
| Column | Type | Description |
|--------|------|-------------|
| `date` | date | Calendar date |
| `sessions` | int | Total web sessions |
| `unique_visitors` | int | Unique visitors |
| `page_views` | int | Total page views |
| `bounce_rate` | float | Proportion of single-page sessions |
| `avg_session_duration_sec` | float | Average session length in seconds |
| `traffic_source` | str | Traffic source channel |

**Note:** `web_traffic.csv` does **not** have a `conversion_rate` column. Conversion must be derived by joining with `orders` data.

---

## Analytical Marts (Derived Tables)

| Table | Derivation | Key Columns |
|-------|-----------|-------------|
| `fact_orders` | `orders` + `customers` + `geography` | order_id, order_date, customer_id, customer_zip, delivery_region, delivery_city, cust_age_group, cust_gender, cust_acquisition_channel, order_status, payment_method, device_type, order_source |
| `fact_order_items` | `order_items` + `products` + `orders` + `fact_orders` | order_id, product_id, quantity, unit_price, category, segment, size, color, price, cogs, line_revenue, line_cogs, delivery_region |
| `fact_returns` | `returns` + `products` | return_id, order_id, product_id, return_reason, return_quantity, refund_amount, category, segment, size |
| `fact_daily_revenue` | Aggregate `fact_order_items` by order_date | date, total_revenue, total_cogs, total_discount, order_count, item_count |
| `fact_customer_behavior` | Group `orders` by customer_id | customer_id, first_order_date, last_order_date, total_orders, avg_inter_order_gap |
| `fact_web_traffic_daily` | Aggregate `web_traffic.csv` by date | date, total_sessions, total_page_views, avg_bounce_rate, avg_session_duration |
| `fact_web_traffic_by_source` | Aggregate `web_traffic.csv` by date AND traffic_source | date, traffic_source, sessions, bounce_rate, avg_session_duration_sec |
| `fact_inventory_monthly_shift` | `inventory.csv` with 1-month shift | date, prev_month_fill_rate, prev_month_stockout_flag, prev_month_sell_through_rate |

> **Critical inventory leakage fix:** Monthly inventory snapshots are shifted by 1 month. E.g., a snapshot dated 2022-10-31 (October data) becomes a feature usable from 2022-11-01 onwards. Never map a monthly snapshot back to the days of the same month.

> **Critical column name note:** `sales.csv` uses `Date` (capital D). The marts use `date` (lowercase). When joining, rename accordingly.

---

## Table Cardinality Summary

| Relationship | Cardinality |
|-------------|-------------|
| `orders` ↔ `payments` | 1:1 |
| `orders` ↔ `shipments` | 1:0 or 1 |
| `orders` ↔ `returns` | 1:0 or many |
| `orders` ↔ `reviews` | 1:0 or many (~20% of delivered orders) |
| `order_items` ↔ `promotions` | many:0 or 1 |
| `products` ↔ `inventory` | 1:many (1 row per product per month) |
| `customers` ↔ `orders` | 1:many |
