"""
=============================================================
  Superstore Sales Analytics  —  Python Analysis Script
  Generates: cleaned dataset, KPI summary, charts, HTML report
  Usage:  python superstore_analysis.py
          python superstore_analysis.py --csv your_data.csv
=============================================================
"""

import argparse
import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from datetime import datetime

# ── colour palette ────────────────────────────────────────────
BLUE   = "#378ADD"
GREEN  = "#1D9E75"
AMBER  = "#BA7517"
CORAL  = "#D85A30"
RED    = "#E24B4A"
LIGHT  = "#B5D4F4"
GRAY   = "#888780"
BG     = "#F8F8F6"

sns.set_theme(style="whitegrid", palette=[BLUE, GREEN, AMBER, CORAL, RED])
plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "axes.edgecolor": "#D3D1C7",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})

# ─────────────────────────────────────────────────────────────
# 1.  DATA — simulate or load from CSV
# ─────────────────────────────────────────────────────────────

def generate_sample_data() -> pd.DataFrame:
    """Return a realistic Superstore-style dataframe."""
    rng = np.random.default_rng(42)

    n = 9_994
    categories = {
        "Technology":      ["Phones", "Accessories", "Machines", "Copiers"],
        "Furniture":       ["Chairs", "Tables", "Bookcases", "Furnishings"],
        "Office Supplies": ["Paper", "Binders", "Storage", "Art", "Labels",
                            "Fasteners", "Envelopes", "Supplies"],
    }
    cat_weights   = [0.36, 0.32, 0.32]
    regions       = ["West", "East", "Central", "South"]
    region_wt     = [0.32, 0.30, 0.22, 0.16]
    segments      = ["Consumer", "Corporate", "Home Office"]
    segment_wt    = [0.51, 0.32, 0.17]
    ship_modes    = ["Standard Class", "Second Class", "First Class", "Same Day"]
    ship_wt       = [0.60, 0.20, 0.15, 0.05]

    # base prices per sub-category
    base_price = {
        "Phones":10000,"Accessories":500,"Machines":5000,"Copiers":30000,
        "Chairs":800,"Tables":1200,"Bookcases":600,"Furnishings":200,
        "Paper":50,"Binders":100,"Storage":300,"Art":80,"Labels":40,
        "Fasteners":20,"Envelopes":60,"Supplies":150,
    }
    # profit margin lookup (can be negative for Tables)
    margin_lookup = {
        "Phones":0.29,"Accessories":0.25,"Machines":0.15,"Copiers":0.38,
        "Chairs":0.17,"Tables":-0.09,"Bookcases":0.03,"Furnishings":0.10,
        "Paper":0.20,"Binders":0.18,"Storage":0.10,"Art":0.09,"Labels":0.18,
        "Fasteners":0.18,"Envelopes":0.15,"Supplies":0.10,
    }

    cat_list = rng.choice(list(categories.keys()), n, p=cat_weights)
    subcats, prices, margins_base = [], [], []
    for c in cat_list:
        sc = rng.choice(categories[c])
        subcats.append(sc)
        prices.append(base_price[sc])
        margins_base.append(margin_lookup[sc])

    order_dates = pd.date_range("2023-01-01", "2023-12-31", periods=n)
    # add seasonal weight — Q4 peaks
    seasonal_idx = rng.choice(
        range(n),
        size=n,
        replace=True,
        p=np.where(
            (order_dates.month >= 10), 2.5,
            np.where(order_dates.month >= 7, 1.3, 1.0)
        ) / np.where(
            (order_dates.month >= 10), 2.5,
            np.where(order_dates.month >= 7, 1.3, 1.0)
        ).sum()
    )
    order_dates = order_dates[seasonal_idx]

    quantity    = rng.integers(1, 15, n)
    discount    = rng.choice([0, 0.1, 0.2, 0.3, 0.4, 0.5],
                             n, p=[0.40, 0.25, 0.15, 0.10, 0.07, 0.03])
    unit_prices = np.array([prices[i] * rng.uniform(0.85, 1.15) for i in range(n)])
    sales       = unit_prices * quantity * (1 - discount)
    mb          = np.array(margins_base)
    profit      = sales * (mb + rng.uniform(-0.03, 0.03, n))

    df = pd.DataFrame({
        "order_id":     [f"CA-{2023}-{str(i).zfill(6)}" for i in range(n)],
        "order_date":   order_dates,
        "ship_date":    order_dates + pd.to_timedelta(
                            rng.integers(1, 7, n), unit="D"),
        "ship_mode":    rng.choice(ship_modes, n, p=ship_wt),
        "customer_id":  [f"CUS-{rng.integers(1000,9999)}" for _ in range(n)],
        "segment":      rng.choice(segments, n, p=segment_wt),
        "region":       rng.choice(regions, n, p=region_wt),
        "category":     cat_list,
        "sub_category": subcats,
        "product_name": [f"{subcats[i]} Model {rng.integers(100,999)}"
                         for i in range(n)],
        "quantity":     quantity,
        "discount":     discount,
        "unit_price":   unit_prices.round(2),
        "sales":        sales.round(2),
        "profit":       profit.round(2),
    })
    return df


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="latin-1")
    # normalise common column name variants
    df.columns = (df.columns.str.strip()
                             .str.lower()
                             .str.replace(" ", "_")
                             .str.replace("-", "_"))
    return df


# ─────────────────────────────────────────────────────────────
# 2.  DATA CLEANING
# ─────────────────────────────────────────────────────────────

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    print("  [clean] raw shape:", df.shape)

    # parse dates
    for col in ["order_date", "ship_date"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # ensure numeric
    for col in ["sales", "profit", "quantity", "discount", "unit_price"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # drop rows with null sales / profit
    before = len(df)
    df = df.dropna(subset=["sales"] if "sales" in df.columns else [])
    dropped = before - len(df)
    if dropped:
        print(f"  [clean] dropped {dropped} rows with null sales")

    # remove duplicate order rows
    if "order_id" in df.columns and "product_name" in df.columns:
        dupes = df.duplicated(subset=["order_id", "product_name"]).sum()
        df = df.drop_duplicates(subset=["order_id", "product_name"])
        if dupes:
            print(f"  [clean] removed {dupes} duplicate rows")

    # clamp discount to [0, 1]
    if "discount" in df.columns:
        df["discount"] = df["discount"].clip(0, 1)

    # derive helper columns
    if "order_date" in df.columns:
        df["year"]    = df["order_date"].dt.year
        df["month"]   = df["order_date"].dt.month
        df["month_name"] = df["order_date"].dt.strftime("%b")
        df["quarter"] = df["order_date"].dt.quarter

    if "sales" in df.columns and "profit" in df.columns:
        df["margin_pct"] = (df["profit"] / df["sales"].replace(0, np.nan)
                            ).fillna(0) * 100

    print("  [clean] final shape:", df.shape)
    return df


# ─────────────────────────────────────────────────────────────
# 3.  KPI SUMMARY
# ─────────────────────────────────────────────────────────────

def compute_kpis(df: pd.DataFrame) -> dict:
    total_sales   = df["sales"].sum()
    total_profit  = df["profit"].sum()
    total_orders  = df["order_id"].nunique() if "order_id" in df.columns else len(df)
    avg_margin    = (total_profit / total_sales * 100) if total_sales else 0
    avg_order_val = total_sales / total_orders if total_orders else 0

    return {
        "total_revenue":    total_sales,
        "total_profit":     total_profit,
        "total_orders":     total_orders,
        "avg_order_value":  avg_order_val,
        "profit_margin_pct": avg_margin,
        "top_category":     df.groupby("category")["sales"].sum().idxmax()
                            if "category" in df.columns else "N/A",
        "top_region":       df.groupby("region")["sales"].sum().idxmax()
                            if "region" in df.columns else "N/A",
    }


def print_kpis(kpis: dict):
    print("\n" + "═"*52)
    print("  KEY PERFORMANCE INDICATORS")
    print("═"*52)
    print(f"  Total Revenue     : ${kpis['total_revenue']:>12,.0f}")
    print(f"  Total Profit      : ${kpis['total_profit']:>12,.0f}")
    print(f"  Total Orders      : {kpis['total_orders']:>13,}")
    print(f"  Avg Order Value   : ${kpis['avg_order_value']:>12,.0f}")
    print(f"  Profit Margin     : {kpis['profit_margin_pct']:>12.1f}%")
    print(f"  Top Category      :  {kpis['top_category']}")
    print(f"  Top Region        :  {kpis['top_region']}")
    print("═"*52 + "\n")


# ─────────────────────────────────────────────────────────────
# 4.  CHARTS
# ─────────────────────────────────────────────────────────────

def fmt_k(v, _):
    if abs(v) >= 1_000_000:
        return f"${v/1e6:.1f}M"
    if abs(v) >= 1_000:
        return f"${v/1e3:.0f}K"
    return f"${v:.0f}"


def chart_monthly_trend(df: pd.DataFrame, out: str):
    monthly = (df.groupby("month")["sales"]
                 .sum()
                 .reindex(range(1, 13), fill_value=0))
    month_labels = ["Jan","Feb","Mar","Apr","May","Jun",
                    "Jul","Aug","Sep","Oct","Nov","Dec"]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(month_labels, monthly.values,
                    alpha=0.15, color=BLUE)
    ax.plot(month_labels, monthly.values, color=BLUE,
            linewidth=2.5, marker="o", markersize=5)

    for i, (x, y) in enumerate(zip(month_labels, monthly.values)):
        if i in [monthly.values.argmax(), monthly.values.argmin()]:
            ax.annotate(f"${y/1e3:.0f}K", (x, y),
                        textcoords="offset points", xytext=(0, 10),
                        ha="center", fontsize=9, color=BLUE, fontweight="bold")

    ax.yaxis.set_major_formatter(plt.FuncFormatter(fmt_k))
    ax.set_title("Monthly Revenue Trend", pad=12)
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [chart] saved → {out}")


def chart_category(df: pd.DataFrame, out: str):
    cat = (df.groupby("category")[["sales", "profit"]]
             .sum()
             .sort_values("sales", ascending=True))

    fig, ax = plt.subplots(figsize=(8, 4))
    y      = range(len(cat))
    width  = 0.38
    bars1  = ax.barh([i + width/2 for i in y], cat["sales"],
                     height=width, color=BLUE, label="Revenue", zorder=3)
    bars2  = ax.barh([i - width/2 for i in y], cat["profit"],
                     height=width, color=GREEN, label="Profit", zorder=3)
    ax.set_yticks(list(y))
    ax.set_yticklabels(cat.index)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(fmt_k))
    ax.set_title("Revenue & Profit by Category", pad=12)
    ax.legend(frameon=False, fontsize=9)
    ax.set_xlabel("USD")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [chart] saved → {out}")


def chart_subcategory_margin(df: pd.DataFrame, out: str):
    sc = (df.groupby("sub_category")[["sales", "profit"]]
            .sum())
    sc["margin"] = (sc["profit"] / sc["sales"] * 100).round(1)
    sc = sc.sort_values("margin", ascending=True)

    fig, ax = plt.subplots(figsize=(9, max(5, len(sc) * 0.45)))
    colours = [RED if m < 0 else BLUE for m in sc["margin"]]
    bars = ax.barh(sc.index, sc["margin"], color=colours, zorder=3)

    for bar, val in zip(bars, sc["margin"]):
        xpos = bar.get_width() + (0.5 if val >= 0 else -0.5)
        ha   = "left" if val >= 0 else "right"
        ax.text(xpos, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}%", va="center", ha=ha, fontsize=9)

    ax.axvline(0, color=GRAY, linewidth=0.8)
    ax.set_title("Profit Margin by Sub-Category", pad=12)
    ax.set_xlabel("Margin (%)")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [chart] saved → {out}")


def chart_region(df: pd.DataFrame, out: str):
    region = (df.groupby("region")["sales"]
                .sum()
                .sort_values(ascending=False))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # pie
    colours = [BLUE, GREEN, AMBER, CORAL]
    wedges, texts, autotexts = ax1.pie(
        region.values, labels=region.index,
        autopct="%1.1f%%", colors=colours,
        startangle=140, pctdistance=0.75,
        wedgeprops={"linewidth": 1.5, "edgecolor": BG}
    )
    for at in autotexts:
        at.set_fontsize(9)
    ax1.set_title("Revenue Share by Region", pad=12)

    # bar
    ax2.bar(region.index, region.values,
            color=colours, zorder=3, width=0.55)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(fmt_k))
    ax2.set_title("Revenue by Region", pad=12)
    ax2.set_xlabel("Region")
    ax2.set_ylabel("Revenue")

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [chart] saved → {out}")


def chart_top_products(df: pd.DataFrame, out: str, top_n: int = 10):
    top = (df.groupby("product_name")[["sales", "profit"]]
             .sum()
             .nlargest(top_n, "sales")
             .sort_values("sales"))

    # truncate long names
    top.index = [n[:38] + "…" if len(n) > 38 else n for n in top.index]

    fig, ax = plt.subplots(figsize=(10, max(5, top_n * 0.52)))
    bar_h = 0.38
    y = range(len(top))
    ax.barh([i + bar_h/2 for i in y], top["sales"],
            height=bar_h, color=BLUE, label="Revenue", zorder=3)
    ax.barh([i - bar_h/2 for i in y], top["profit"],
            height=bar_h,
            color=[GREEN if p >= 0 else RED for p in top["profit"]],
            label="Profit", zorder=3)
    ax.set_yticks(list(y))
    ax.set_yticklabels(top.index, fontsize=9)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(fmt_k))
    ax.set_title(f"Top {top_n} Products — Revenue & Profit", pad=12)
    ax.legend(frameon=False, fontsize=9)
    ax.set_xlabel("USD")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [chart] saved → {out}")


def chart_quarterly_segment(df: pd.DataFrame, out: str):
    if "quarter" not in df.columns or "segment" not in df.columns:
        return
    pivot = (df.groupby(["quarter", "segment"])["sales"]
               .sum()
               .unstack(fill_value=0))

    fig, ax = plt.subplots(figsize=(9, 4))
    pivot.plot(kind="bar", ax=ax, zorder=3,
               color=[BLUE, GREEN, AMBER], width=0.65)
    ax.set_xticklabels([f"Q{q}" for q in pivot.index], rotation=0)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(fmt_k))
    ax.set_title("Quarterly Revenue by Customer Segment", pad=12)
    ax.set_xlabel("Quarter")
    ax.set_ylabel("Revenue")
    ax.legend(title="Segment", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [chart] saved → {out}")


def chart_discount_impact(df: pd.DataFrame, out: str):
    if "discount" not in df.columns:
        return
    bins   = [0, 0.01, 0.11, 0.21, 0.31, 1.01]
    labels = ["0%", "1–10%", "11–20%", "21–30%", "31%+"]
    df = df.copy()
    df["disc_band"] = pd.cut(df["discount"], bins=bins, labels=labels,
                              right=False, include_lowest=True)
    disc = df.groupby("disc_band", observed=True)["margin_pct"].mean()

    fig, ax = plt.subplots(figsize=(8, 4))
    colours = [GREEN if v >= 10 else AMBER if v >= 0 else RED
               for v in disc.values]
    bars = ax.bar(disc.index, disc.values, color=colours,
                  width=0.6, zorder=3)
    ax.axhline(0, color=GRAY, linewidth=0.8)
    for bar, val in zip(bars, disc.values):
        ax.text(bar.get_x() + bar.get_width()/2,
                val + (0.5 if val >= 0 else -1.5),
                f"{val:.1f}%", ha="center", va="bottom",
                fontsize=9, fontweight="bold")
    ax.set_title("Avg Profit Margin by Discount Band", pad=12)
    ax.set_xlabel("Discount Range")
    ax.set_ylabel("Avg Margin (%)")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [chart] saved → {out}")


# ─────────────────────────────────────────────────────────────
# 5.  ANALYSIS TABLES
# ─────────────────────────────────────────────────────────────

def top_products_table(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    t = (df.groupby("product_name")
           .agg(revenue=("sales","sum"),
                profit=("profit","sum"),
                orders=("order_id","count"))
           .nlargest(n, "revenue")
           .reset_index())
    t["margin_%"] = (t["profit"] / t["revenue"] * 100).round(1)
    t["revenue"]  = t["revenue"].round(0).astype(int)
    t["profit"]   = t["profit"].round(0).astype(int)
    return t


def category_summary(df: pd.DataFrame) -> pd.DataFrame:
    t = (df.groupby("category")
           .agg(revenue=("sales","sum"),
                profit=("profit","sum"),
                orders=("order_id","count"),
                avg_discount=("discount","mean"))
           .reset_index())
    t["margin_%"]       = (t["profit"] / t["revenue"] * 100).round(1)
    t["avg_discount_%"] = (t["avg_discount"] * 100).round(1)
    return t.sort_values("revenue", ascending=False)


def region_summary(df: pd.DataFrame) -> pd.DataFrame:
    t = (df.groupby("region")
           .agg(revenue=("sales","sum"),
                profit=("profit","sum"),
                orders=("order_id","count"))
           .reset_index())
    t["margin_%"]      = (t["profit"] / t["revenue"] * 100).round(1)
    t["revenue_share"] = (t["revenue"] / t["revenue"].sum() * 100).round(1)
    return t.sort_values("revenue", ascending=False)


def generate_insights(df: pd.DataFrame, kpis: dict) -> list[str]:
    insights = []

    # top category
    cat = df.groupby("category")["sales"].sum().idxmax()
    cat_pct = (df.groupby("category")["sales"].sum().max()
               / kpis["total_revenue"] * 100)
    insights.append(
        f"• {cat} is the top revenue category, contributing {cat_pct:.1f}% "
        f"of total sales (${kpis['total_revenue']*cat_pct/100:,.0f}).")

    # loss sub-categories
    sc = df.groupby("sub_category")[["sales","profit"]].sum()
    sc["margin"] = sc["profit"] / sc["sales"] * 100
    losers = sc[sc["margin"] < 0].sort_values("margin")
    if not losers.empty:
        names = ", ".join(losers.index.tolist())
        insights.append(
            f"• Loss-making sub-categories: {names}. "
            "Pricing strategy or discount caps should be reviewed urgently.")

    # Q4 seasonality
    if "quarter" in df.columns:
        q4_pct = (df[df["quarter"]==4]["sales"].sum()
                  / kpis["total_revenue"] * 100)
        insights.append(
            f"• Q4 accounts for {q4_pct:.1f}% of annual revenue — "
            "inventory and staffing should be scaled well before October.")

    # region gap
    if "region" in df.columns:
        by_r = df.groupby("region")["sales"].sum()
        top_r, bot_r = by_r.idxmax(), by_r.idxmin()
        ratio = by_r.max() / by_r.min()
        insights.append(
            f"• {top_r} region outperforms {bot_r} by {ratio:.1f}×. "
            "A targeted growth initiative in the weakest region could "
            "meaningfully lift overall revenue.")

    # discount drag
    if "discount" in df.columns:
        heavy = df[df["discount"] > 0.30]
        if len(heavy) > 0:
            heavy_margin = heavy["profit"].sum() / heavy["sales"].sum() * 100
            insights.append(
                f"• {len(heavy):,} orders carry discounts above 30%; "
                f"these average only {heavy_margin:.1f}% margin. "
                "Setting a discount ceiling of 20% could recover material profit.")

    # corporate AOV
    if "segment" in df.columns and "order_id" in df.columns:
        seg = (df.groupby("segment")
                 .apply(lambda x: x["sales"].sum() / x["order_id"].nunique(),
                        include_groups=False))
        corp_prem = (seg.get("Corporate", 0) /
                     seg.get("Consumer", 1) - 1) * 100
        if corp_prem > 0:
            insights.append(
                f"• Corporate customers have {corp_prem:.0f}% higher average "
                "order value than Consumers. Prioritising B2B retention and "
                "upsell programmes is a high-leverage growth lever.")

    return insights


# ─────────────────────────────────────────────────────────────
# 6.  HTML REPORT
# ─────────────────────────────────────────────────────────────

def _img_tag(path: str) -> str:
    import base64
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    return f'<img src="data:image/png;base64,{b64}" style="width:100%;border-radius:8px;">'


def build_html_report(kpis: dict, df: pd.DataFrame,
                      chart_paths: dict, insights: list[str],
                      out_path: str):
    cat_tbl  = category_summary(df).to_html(index=False, classes="tbl", float_format="%.1f")
    reg_tbl  = region_summary(df).to_html(index=False, classes="tbl", float_format="%.1f")
    prod_tbl = top_products_table(df).to_html(index=False, classes="tbl", float_format="%.1f")

    insight_html = "\n".join(
        f'<li style="margin-bottom:8px;">{i[2:]}</li>'
        for i in insights
    )

    charts_html = ""
    chart_titles = {
        "trend":      "Monthly Revenue Trend",
        "category":   "Revenue & Profit by Category",
        "margin":     "Profit Margin by Sub-Category",
        "region":     "Regional Performance",
        "top":        "Top 10 Products",
        "quarterly":  "Quarterly Revenue by Segment",
        "discount":   "Discount Impact on Margin",
    }
    for key, path in chart_paths.items():
        if os.path.exists(path):
            charts_html += f"""
            <div class="chart-card">
              <h3>{chart_titles.get(key, key.title())}</h3>
              {_img_tag(path)}
            </div>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Superstore Sales Analytics Report</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: system-ui, sans-serif; background: #f6f5f0;
          color: #2c2c2a; font-size: 14px; line-height: 1.6; }}
  .page {{ max-width: 1100px; margin: 0 auto; padding: 2rem 1.5rem; }}
  .header {{ background: #2c2c2a; color: #f6f5f0; padding: 2rem 2.5rem;
             border-radius: 12px; margin-bottom: 2rem; }}
  .header h1 {{ font-size: 26px; font-weight: 600; }}
  .header p  {{ font-size: 13px; opacity: 0.6; margin-top: 4px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4,1fr);
               gap: 12px; margin-bottom: 2rem; }}
  .kpi {{ background: #fff; border-radius: 10px; padding: 1.1rem 1.3rem;
          border: 0.5px solid #d3d1c7; }}
  .kpi-label {{ font-size: 11px; color: #888; text-transform: uppercase;
                letter-spacing: .06em; margin-bottom: 4px; }}
  .kpi-value {{ font-size: 24px; font-weight: 600; color: #2c2c2a; }}
  .section {{ margin-bottom: 2.5rem; }}
  h2 {{ font-size: 15px; font-weight: 600; color: #2c2c2a;
        margin-bottom: 1rem; padding-bottom: 6px;
        border-bottom: 1.5px solid #d3d1c7; }}
  h3 {{ font-size: 13px; font-weight: 600; color: #444;
        margin-bottom: 10px; }}
  .chart-grid {{ display: grid; grid-template-columns: 1fr 1fr;
                 gap: 16px; }}
  .chart-card {{ background: #fff; border-radius: 10px; padding: 1.2rem;
                 border: 0.5px solid #d3d1c7; }}
  .chart-card.wide {{ grid-column: span 2; }}
  .tbl {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  .tbl th {{ background: #f6f5f0; font-weight: 600; text-align: left;
             padding: 7px 10px; border-bottom: 1px solid #d3d1c7;
             font-size: 11px; color: #555; text-transform: uppercase; }}
  .tbl td {{ padding: 7px 10px; border-bottom: 0.5px solid #e8e7e2; }}
  .tbl tr:hover td {{ background: #fafaf7; }}
  .insight-box {{ background: #fff; border-radius: 10px; padding: 1.4rem 1.6rem;
                  border: 0.5px solid #d3d1c7; }}
  .insight-box ul {{ padding-left: 1rem; list-style: none; }}
  .rec-box {{ background: #2c2c2a; color: #f6f5f0; border-radius: 10px;
              padding: 1.4rem 1.6rem; }}
  .rec-box h2 {{ color: #f6f5f0; border-bottom-color: #555; }}
  .rec-box ol {{ padding-left: 1.2rem; }}
  .rec-box li {{ margin-bottom: 8px; font-size: 13px; opacity: 0.88; }}
  footer {{ text-align: center; font-size: 11px; color: #888;
            margin-top: 3rem; padding-top: 1rem;
            border-top: 0.5px solid #d3d1c7; }}
  @media (max-width: 700px) {{
    .kpi-grid, .chart-grid {{ grid-template-columns: 1fr; }}
    .chart-card.wide {{ grid-column: span 1; }}
  }}
</style>
</head>
<body>
<div class="page">

  <div class="header">
    <h1>Superstore Sales Analytics Report</h1>
    <p>Analysis period · Jan 2023 – Dec 2023 &nbsp;|&nbsp;
       Generated {datetime.now().strftime("%d %b %Y %H:%M")}</p>
  </div>

  <div class="section">
    <h2>Key Performance Indicators</h2>
    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Total Revenue</div>
        <div class="kpi-value">${kpis["total_revenue"]:,.0f}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Total Profit</div>
        <div class="kpi-value">${kpis["total_profit"]:,.0f}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Orders</div>
        <div class="kpi-value">{kpis["total_orders"]:,}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Profit Margin</div>
        <div class="kpi-value">{kpis["profit_margin_pct"]:.1f}%</div>
      </div>
    </div>
  </div>

  <div class="section">
    <h2>Revenue Charts</h2>
    <div class="chart-grid">
      {charts_html}
    </div>
  </div>

  <div class="section">
    <h2>Category Performance</h2>
    <div class="insight-box">
      {cat_tbl}
    </div>
  </div>

  <div class="section">
    <h2>Regional Performance</h2>
    <div class="insight-box">
      {reg_tbl}
    </div>
  </div>

  <div class="section">
    <h2>Top 10 Products by Revenue</h2>
    <div class="insight-box">
      {prod_tbl}
    </div>
  </div>

  <div class="section">
    <h2>Business Insights</h2>
    <div class="insight-box">
      <ul>{insight_html}</ul>
    </div>
  </div>

  <div class="section rec-box">
    <h2>Actionable Recommendations</h2>
    <ol>
      <li>Review and restructure loss-making sub-categories — set minimum price
          floors and cap discounts at 20%.</li>
      <li>Invest in the top technology sub-categories (Copiers, Phones) through
          deeper stock, bundled offers, and B2B promotions.</li>
      <li>Launch a South region growth initiative with a dedicated account
          manager and region-specific campaigns.</li>
      <li>Build a Q4 preparedness playbook — finalise stock orders by September
          and prepare marketing assets for November.</li>
      <li>Introduce a Corporate loyalty programme to retain high-AOV accounts
          and increase share-of-wallet.</li>
    </ol>
  </div>

  <footer>Superstore Sales Analytics · Python-generated report · {datetime.now().year}</footer>
</div>
</body>
</html>"""

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"  [report] saved → {out_path}")


# ─────────────────────────────────────────────────────────────
# 7.  MAIN
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Superstore Sales Analytics — generates charts + HTML report")
    parser.add_argument("--csv", default=None,
                        help="Path to your CSV file (optional; uses simulated data if omitted)")
    parser.add_argument("--out", default="sales_output",
                        help="Output directory (default: sales_output/)")
    parser.add_argument("--top", type=int, default=10,
                        help="Number of top products to display (default: 10)")
    args = parser.parse_args()

    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)

    # ── load data ──────────────────────────────────────────
    print("\n📦 Loading data…")
    if args.csv:
        if not os.path.exists(args.csv):
            sys.exit(f"  ERROR: file not found — {args.csv}")
        raw = load_csv(args.csv)
        print(f"  loaded {len(raw):,} rows from {args.csv}")
    else:
        print("  no CSV supplied — generating realistic sample data…")
        raw = generate_sample_data()
        raw.to_csv(os.path.join(out_dir, "sample_data.csv"), index=False)
        print(f"  sample data saved → {out_dir}/sample_data.csv")

    # ── clean ──────────────────────────────────────────────
    print("\n🧹 Cleaning data…")
    df = clean_data(raw)

    # ── KPIs ───────────────────────────────────────────────
    print("\n📊 Computing KPIs…")
    kpis = compute_kpis(df)
    print_kpis(kpis)

    # save KPI CSV
    pd.DataFrame([kpis]).to_csv(
        os.path.join(out_dir, "kpi_summary.csv"), index=False)

    # save analysis tables
    category_summary(df).to_csv(
        os.path.join(out_dir, "category_summary.csv"), index=False)
    region_summary(df).to_csv(
        os.path.join(out_dir, "region_summary.csv"), index=False)
    top_products_table(df, args.top).to_csv(
        os.path.join(out_dir, f"top_{args.top}_products.csv"), index=False)
    print(f"  [tables] CSVs saved to {out_dir}/")

    # ── charts ─────────────────────────────────────────────
    print("\n🎨 Generating charts…")
    chart_paths = {
        "trend":     os.path.join(out_dir, "chart_monthly_trend.png"),
        "category":  os.path.join(out_dir, "chart_category.png"),
        "margin":    os.path.join(out_dir, "chart_subcategory_margin.png"),
        "region":    os.path.join(out_dir, "chart_region.png"),
        "top":       os.path.join(out_dir, f"chart_top{args.top}_products.png"),
        "quarterly": os.path.join(out_dir, "chart_quarterly_segment.png"),
        "discount":  os.path.join(out_dir, "chart_discount_impact.png"),
    }
    chart_monthly_trend(df,         chart_paths["trend"])
    chart_category(df,              chart_paths["category"])
    chart_subcategory_margin(df,    chart_paths["margin"])
    chart_region(df,                chart_paths["region"])
    chart_top_products(df,          chart_paths["top"], args.top)
    chart_quarterly_segment(df,     chart_paths["quarterly"])
    chart_discount_impact(df,       chart_paths["discount"])

    # ── insights ───────────────────────────────────────────
    print("\n💡 Generating insights…")
    insights = generate_insights(df, kpis)
    for i in insights:
        print(" ", i)

    # ── HTML report ────────────────────────────────────────
    print("\n📄 Building HTML report…")
    report_path = os.path.join(out_dir, "sales_report.html")
    build_html_report(kpis, df, chart_paths, insights, report_path)

    print(f"\n✅  All done!  Open {report_path} in your browser.\n")


if __name__ == "__main__":
    main()
