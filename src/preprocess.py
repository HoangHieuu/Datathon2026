"""Preprocessing utilities for Datathon 2026."""

import pandas as pd
import numpy as np
from src.config import SEED


def load_sales(train=True):
    """Load sales.csv (training target).

    Args:
        train: If True, load sales.csv. If False, load sample_submission.csv for schema.
    """
    from src.config import SALES_FILE, SAMPLE_SUBMISSION_FILE
    path = SALES_FILE if train else SAMPLE_SUBMISSION_FILE
    df = pd.read_csv(path, parse_dates=["Date"])
    return df


def load_orders():
    """Load orders.csv with date parsing."""
    from src.config import ORDERS_FILE
    df = pd.read_csv(ORDERS_FILE, parse_dates=["order_date"])
    return df


def load_order_items():
    """Load order_items.csv."""
    from src.config import ORDER_ITEMS_FILE
    df = pd.read_csv(ORDER_ITEMS_FILE)
    return df


def load_products():
    """Load products.csv."""
    from src.config import PRODUCTS_FILE
    df = pd.read_csv(PRODUCTS_FILE)
    return df


def load_customers():
    """Load customers.csv with date parsing."""
    from src.config import CUSTOMERS_FILE
    df = pd.read_csv(CUSTOMERS_FILE, parse_dates=["signup_date"])
    return df


def load_payments():
    """Load payments.csv."""
    from src.config import PAYMENTS_FILE
    df = pd.read_csv(PAYMENTS_FILE)
    return df


def load_promotions():
    """Load promotions.csv with date parsing."""
    from src.config import PROMOTIONS_FILE
    df = pd.read_csv(PROMOTIONS_FILE, parse_dates=["start_date", "end_date"])
    return df


def load_returns():
    """Load returns.csv with date parsing."""
    from src.config import RETURNS_FILE
    df = pd.read_csv(RETURNS_FILE, parse_dates=["return_date"])
    return df


def load_shipments():
    """Load shipments.csv with date parsing."""
    from src.config import SHIPMENTS_FILE
    df = pd.read_csv(SHIPMENTS_FILE, parse_dates=["ship_date", "delivery_date"])
    return df


def load_reviews():
    """Load reviews.csv with date parsing."""
    from src.config import REVIEWS_FILE
    df = pd.read_csv(REVIEWS_FILE, parse_dates=["review_date"])
    return df


def load_geography():
    """Load geography.csv."""
    from src.config import GEOGRAPHY_FILE
    df = pd.read_csv(GEOGRAPHY_FILE)
    return df


def load_inventory():
    """Load inventory.csv with date parsing."""
    from src.config import INVENTORY_FILE
    df = pd.read_csv(INVENTORY_FILE, parse_dates=["snapshot_date"])
    return df


def load_web_traffic():
    """Load web_traffic.csv with date parsing."""
    from src.config import WEB_TRAFFIC_FILE
    df = pd.read_csv(WEB_TRAFFIC_FILE, parse_dates=["date"])
    return df


def set_seed(seed=None):
    """Set random seed for reproducibility."""
    import random
    import os
    import torch

    if seed is None:
        from src.config import SEED
        seed = SEED

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
    except ImportError:
        pass
