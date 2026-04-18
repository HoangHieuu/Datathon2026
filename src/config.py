"""Datathon 2026 — Configuration file."""

import os as _os

_PROJECT_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))

# Random seed for reproducibility
SEED = 42

# Paths
DATA_DIR = _os.path.join(_PROJECT_ROOT, "dataset")
OUTPUTS_DIR = _os.path.join(_PROJECT_ROOT, "outputs")
NOTEBOOKS_DIR = _os.path.join(_PROJECT_ROOT, "notebooks")
REPORT_DIR = _os.path.join(_PROJECT_ROOT, "report")

# Output paths
OUTPUT_FIGURES = _os.path.join(OUTPUTS_DIR, "figures")
OUTPUT_TABLES = _os.path.join(OUTPUTS_DIR, "tables")
SUBMISSION_FILE = _os.path.join(OUTPUTS_DIR, "submission.csv")

# Data files
SALES_FILE = _os.path.join(DATA_DIR, "sales.csv")
SAMPLE_SUBMISSION_FILE = _os.path.join(DATA_DIR, "sample_submission.csv")
PRODUCTS_FILE = _os.path.join(DATA_DIR, "products.csv")
CUSTOMERS_FILE = _os.path.join(DATA_DIR, "customers.csv")
ORDERS_FILE = _os.path.join(DATA_DIR, "orders.csv")
ORDER_ITEMS_FILE = _os.path.join(DATA_DIR, "order_items.csv")
PAYMENTS_FILE = _os.path.join(DATA_DIR, "payments.csv")
SHIPMENTS_FILE = _os.path.join(DATA_DIR, "shipments.csv")
RETURNS_FILE = _os.path.join(DATA_DIR, "returns.csv")
REVIEWS_FILE = _os.path.join(DATA_DIR, "reviews.csv")
PROMOTIONS_FILE = _os.path.join(DATA_DIR, "promotions.csv")
GEOGRAPHY_FILE = _os.path.join(DATA_DIR, "geography.csv")
INVENTORY_FILE = _os.path.join(DATA_DIR, "inventory.csv")
WEB_TRAFFIC_FILE = _os.path.join(DATA_DIR, "web_traffic.csv")

# Training period
TRAIN_START = "2012-07-04"
TRAIN_END = "2022-12-31"

# Test period
TEST_START = "2023-01-01"
TEST_END = "2024-07-01"
