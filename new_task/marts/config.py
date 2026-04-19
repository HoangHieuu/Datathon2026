"""Datathon 2026 — New Marts configuration."""

import os
import inspect as _inspect

# Resolve paths relative to the actual file location on disk
_THIS_FILE  = _inspect.getfile(_inspect.currentframe())            # …/new_task/marts/config.py
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_THIS_FILE)))  # → Datathon/

MART_DIR  = os.path.join(_PROJECT_ROOT, "new_task", "marts")
CHART_DIR = os.path.join(_PROJECT_ROOT, "new_task", "charts")
os.makedirs(MART_DIR,  exist_ok=True)
os.makedirs(CHART_DIR, exist_ok=True)

# Source data lives in Datathon/dataset/
DATA_DIR = os.path.join(_PROJECT_ROOT, "dataset")

ORDERS_FILE      = os.path.join(DATA_DIR, "orders.csv")
ORDER_ITEMS_FILE = os.path.join(DATA_DIR, "order_items.csv")
PAYMENTS_FILE    = os.path.join(DATA_DIR, "payments.csv")
SHIPMENTS_FILE   = os.path.join(DATA_DIR, "shipments.csv")
RETURNS_FILE     = os.path.join(DATA_DIR, "returns.csv")
CUSTOMERS_FILE   = os.path.join(DATA_DIR, "customers.csv")
PRODUCTS_FILE    = os.path.join(DATA_DIR, "products.csv")
PROMOTIONS_FILE  = os.path.join(DATA_DIR, "promotions.csv")
INVENTORY_FILE   = os.path.join(DATA_DIR, "inventory.csv")
WEB_TRAFFIC_FILE = os.path.join(DATA_DIR, "web_traffic.csv")
REVIEWS_FILE     = os.path.join(DATA_DIR, "reviews.csv")
GEOGRAPHY_FILE  = os.path.join(DATA_DIR, "geography.csv")
