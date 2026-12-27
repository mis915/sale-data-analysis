"""
analytics.py - calculations behind the "Sales Drop", "Problems & Wins" and "Vendor Payments" tabs.

No Streamlit in here: every function takes DataFrames and returns DataFrames / dicts, so it can be tested alone.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from etl import norm_po, party_key, standardize

DAY = pd.Timedelta(days=1)


def _inr(v) -> str:
    if v is None or pd.isna(v):
        return "–"
    a, s = abs(v), "-" if v < 0 else ""
    if a >= 1e7:
        return f"{s}₹{a / 1e7:.2f} Cr"
    if a >= 1e5:
        return f"{s}₹{a / 1e5:.2f} L"
    return f"{s}₹{a:,.0f}"


def count_of(k: int, one: str, many: str | None = None) -> str:
    """1 bill / 3 bills"""
    return f"{k:,} {one if k == 1 else many or one + 's'}"


def _div(a, b):
    return a / b if b else np.nan


# ======================================================================================
# 1. SALES DROP
# ======================================================================================

DROP_DIMS = {
    "Party": "party", "Brand": "brand", "Category": "category", "Item": "item", "State": "state", "City": "city",
    "Zone": "zone", "Salesman": "salesman", "Sales manager": "sales_manager", "Tour": "tour", "Size": "size",
    "Finish": "finish", "Delivery partner": "delivery_partner_po",
}
# metric -> (column, date column). Dispatch figures use the dispatch date: recent POs are not dispatched yet, so
# dating them by PO date would always look like a fall.
DROP_METRICS = {
    "Order value": ("order_value", "po_date"), "Order qty": ("order_qty", "po_date"),
    "Gross profit (ordered)": ("gp_ordered", "po_date"),
    "Dispatched value": ("dispatch_value", "dispatch_day"), "Dispatched qty": ("dispatch_qty", "dispatch_day"),
}
PERIOD_MODES = ["Last 30 days vs previous 30", "Last 90 days vs previous 90", "Month to date vs same days last month",
                "Last full month vs month before", "Last 30 days vs same days last year",
                "Financial year to date vs last year", "Custom dates"]


def periods(mode: str, anchor: pd.Timestamp):
    """-> (current start, current end, base start, base end), all inclusive days."""
    a = pd.Timestamp(anchor).normalize()
    ms = a.replace(day=1)
    if mode.startswith("Last 90"):
        return a - 89 * DAY, a, a - 179 * DAY, a - 90 * DAY
    if mode.startswith("Month to date"):
        pm_end = ms - DAY
        ps = pm_end.replace(day=1)
        return ms, a, ps, min(ps + (a - ms), pm_end)
    if mode.startswith("Last full month"):
        ce = ms - DAY
        cs = ce.replace(day=1)
        be = cs - DAY
        return cs, ce, be.replace(day=1), be
    if mode.startswith("Last 30 days vs same"):
        y = pd.DateOffset(years=1)
        return a - 29 * DAY, a, a - 29 * DAY - y, a - y
    if mode.startswith("Financial year"):
        fs = pd.Timestamp(a.year if a.month >= 4 else a.year - 1, 4, 1)
        y = pd.DateOffset(years=1)
        return fs, a, fs - y, a - y
    return a - 29 * DAY, a, a - 59 * DAY, a - 30 * DAY


def prepare_lines(lines: pd.DataFrame, po: pd.DataFrame) -> pd.DataFrame:
    """Order lines with the cleaned PO-level state, a dispatch day, and no blanks in the dimensions."""
    d = lines.copy()
    d["state"] = d["po_no"].map(po.drop_duplicates("po_no").set_index("po_no")["state"]).fillna(d["state"])
    d["dispatch_day"] = d["dispatch_ts"].fillna(d["po_no"].map(po.drop_duplicates("po_no").set_index("po_no")["dispatch_date"]))
    for c in DROP_DIMS.values():
        d[c] = d[c].astype(object).where(d[c].notna(), "Unknown").astype(str)
    return d


def between(df: pd.DataFrame, col: str, a, b) -> pd.DataFrame:
    return df[(df[col] >= a) & (df[col] < pd.Timestamp(b) + DAY)]


def compare(d: pd.DataFrame, by, metric: str, per) -> pd.DataFrame:
    """Base vs current per segment."""
    val, dt = DROP_METRICS[metric]
    by = [by] if isinstance(by, str) else list(by)
    cur = between(d, dt, per[0], per[1]).groupby(by)[val].sum().rename("current")
    base = between(d, dt, per[2], per[3]).groupby(by)[val].sum().rename("base")
    g = pd.concat([base, cur], axis=1).fillna(0.0)
    g["change"] = g["current"] - g["base"]
    g["change_%"] = g["change"] / g["base"].where(g["base"] > 0) * 100
    return g.reset_index().sort_values("change")


def drivers(d: pd.DataFrame, per) -> pd.DataFrame:
    """Split the order-value change into five factors that add up exactly (LMDI decomposition).
    value = clients x orders per client x pieces per order x list price per piece x (1 - discount)"""
    def f(x):
        n, p = x["party"].nunique(), x["po_no"].nunique()
        q, g, v = x["order_qty"].sum(), x["gross_value"].sum(), x["order_value"].sum()
        return np.array([n, _div(p, n), _div(q, p), _div(g, q), _div(v, g)], dtype=float), v

    c, v1 = f(between(d, "po_date", per[0], per[1]))
    b, v0 = f(between(d, "po_date", per[2], per[3]))
    names = ["Number of buying clients", "Orders per client", "Pieces per order", "List price per piece (item mix)", "Price kept after discount"]
    if not (np.all(c > 0) and np.all(b > 0)):
        return pd.DataFrame(columns=["driver", "base", "current", "effect"])
    w = v0 if np.isclose(v1, v0) else (v1 - v0) / np.log(v1 / v0)
    return pd.DataFrame({"driver": names, "base": b, "current": c, "effect": w * np.log(c / b)})


def client_moves(d: pd.DataFrame, metric: str, per) -> pd.DataFrame:
    """Every client labelled Lost / Reduced / Grown / New / Returned."""
    g = compare(d, "party", metric, per)
    first = d.groupby("party")["po_date"].min()
    g = g[(g["base"] != 0) | (g["current"] != 0)].copy()
    is_new = g["party"].map(first) >= per[0]
    g["move"] = np.select(
        [(g["base"] > 0) & (g["current"] <= 0), (g["base"] <= 0) & is_new, g["base"] <= 0, g["change"] < 0],
        ["Lost (no orders now)", "New", "Returned", "Reduced"], default="Grown / same")
    return g


def scan_combinations(d: pd.DataFrame, dims: list[str], metric: str, per, depth: int = 2, min_share: float = 0.5) -> pd.DataFrame:
    """Every 1..depth-way combination of the dimensions, compared base vs current.

    A combination that carries exactly the same numbers as a simpler one is removed (a party in one city would
    otherwise repeat as party, party x city, party x city x state ...).  min_share = smallest segment kept, as % of base.
    """
    val, dt = DROP_METRICS[metric]
    cur, base = between(d, dt, per[0], per[1]), between(d, dt, per[2], per[3])
    x = pd.concat([base, cur], ignore_index=True)
    out_cols = ["level", "combination", "segment", "base", "current", "change", "change_%", "share_of_gross_drop_%"]
    if x.empty or not dims:
        return pd.DataFrame(columns=out_cols)
    v = x[val].fillna(0.0).to_numpy(float)
    is_cur = np.r_[np.zeros(len(base), bool), np.ones(len(cur), bool)]
    vb, vc = np.where(is_cur, 0.0, v), np.where(is_cur, v, 0.0)
    floor = max(abs(vb.sum()), abs(vc.sum())) * min_share / 100
    label = {b: a for a, b in DROP_DIMS.items()}
    code, cats = {}, {}
    for c in dims:
        code[c], cats[c] = pd.factorize(x[c])
    seg: dict[tuple, tuple] = {}  # combo -> (row -> segment id, base per segment, current per segment)
    rows = []
    for k in range(1, depth + 1):
        for combo in combinations(dims, k):
            key = np.zeros(len(x), dtype=np.int64)
            for c in combo:
                key = key * len(cats[c]) + code[c]
            _, first, inv = np.unique(key, return_index=True, return_inverse=True)
            b, c_ = np.bincount(inv, vb), np.bincount(inv, vc)
            keep = np.maximum(np.abs(b), np.abs(c_)) >= max(floor, 1e-9)
            for parent in combinations(combo, k - 1) if k > 1 else ():
                pinv, pb, pc = seg[parent]
                p = pinv[first]
                keep &= ~(np.isclose(pb[p], b) & np.isclose(pc[p], c_))
            if k < depth:
                seg[combo] = (inv, b, c_)
            name = " × ".join(label[c] for c in combo)
            for i in np.flatnonzero(keep):
                r = first[i]
                rows.append((k, name, " · ".join(cats[c][code[c][r]] for c in combo), b[i], c_[i]))
    r = pd.DataFrame(rows, columns=out_cols[:5])
    r["change"] = r["current"] - r["base"]
    r["change_%"] = r["change"] / r["base"].where(r["base"] > 0) * 100
    # gross drop = total lost by falling clients, before growth elsewhere hides it
    by_party = pd.Series(vc - vb).groupby(x["party"].to_numpy()).sum()
    gross = -by_party[by_party < 0].sum()
    r["share_of_gross_drop_%"] = np.where((r["change"] < 0) & (gross > 0), -r["change"] / gross * 100 if gross else 0, 0.0)
    return r.sort_values("change").reset_index(drop=True)


def falling_streaks(d: pd.DataFrame, by: str, metric: str, anchor: pd.Timestamp, months: int = 6) -> pd.DataFrame:
    """Segments whose value fell month after month, counting back from the last FULL month."""
    val, dt = DROP_METRICS[metric]
    last = pd.Timestamp(anchor).to_period("M") - 1
    idx = pd.period_range(last - months + 1, last, freq="M")
    x = d[d[dt].notna()]
    p = x.assign(_m=x[dt].dt.to_period("M")).pivot_table(index=by, columns="_m", values=val, aggfunc="sum", fill_value=0.0)
    p = p.reindex(columns=idx, fill_value=0.0)
    a = p.to_numpy(float)
    streak = np.zeros(len(p), int)
    alive = np.ones(len(p), bool)
    for j in range(a.shape[1] - 1, 0, -1):
        alive &= a[:, j] < a[:, j - 1]
        streak += alive
    out = p.copy()
    out.columns = [c.strftime("%b %y") for c in idx]
    out.insert(0, "months_falling", streak)
    start = a[np.arange(len(a)), a.shape[1] - 1 - streak] if len(a) else []
    out["fall_from_start"] = start - a[:, -1] if len(a) else []
    out = out[out["months_falling"] >= 2].reset_index()
    return out.sort_values(["fall_from_start"], ascending=False)


def silent_clients(po: pd.DataFrame, asof: pd.Timestamp, factor: float = 2.0) -> pd.DataFrame:
    """Clients quiet for longer than `factor` x their own usual gap between orders (needs 3+ order days)."""
    x = po[po["po_date"].notna() & (po["po_date"] < asof + DAY)].assign(day=lambda t: t["po_date"].dt.normalize())
    days = x.drop_duplicates(["party", "day"]).sort_values(["party", "day"])
    days["gap"] = days.groupby("party")["day"].diff().dt.days
    g = days.groupby("party").agg(order_days=("day", "count"), last_order=("day", "max"), usual_gap_days=("gap", "median")).reset_index()
    tot = x.groupby("party").agg(value=("order_value", "sum"), first=("day", "min"), salesman=("salesman", "last")).reset_index()
    g = g.merge(tot, on="party")
    g["days_silent"] = (asof.normalize() - g["last_order"]).dt.days
    span = (g["last_order"] - g["first"]).dt.days.clip(lower=30)
    g["monthly_value_at_risk"] = g["value"] / span * 30
    g["times_usual_gap"] = g["days_silent"] / g["usual_gap_days"]
    g = g[(g["order_days"] >= 3) & (g["times_usual_gap"] >= factor) & (g["days_silent"] >= 15)]
    return g[["party", "salesman", "last_order", "days_silent", "usual_gap_days", "times_usual_gap", "order_days",
              "monthly_value_at_risk"]].sort_values("monthly_value_at_risk", ascending=False)


def service_vs_drop(po: pd.DataFrame, moves: pd.DataFrame, per) -> pd.DataFrame:
    """Service the clients received in the BASE period, split by what they did afterwards."""
    b = between(po, "po_date", per[2], per[3]).merge(moves[["party", "move"]], on="party")
    b = b[b["move"].isin(["Lost (no orders now)", "Reduced", "Grown / same"])]
    b = b.assign(_ot=pd.to_numeric(b["on_time"], errors="coerce"))
    return b.groupby("move").agg(clients=("party", "nunique"), pos=("po_no", "count"), on_time_pct=("_ot", lambda s: s.mean() * 100),
                                 fill_rate_pct=("fill_rate", lambda s: s.mean() * 100), avg_days_to_dispatch=("d_po_to_dispatch", "mean"),
                                 avg_discount=("avg_disc", "mean")).reset_index()


# ======================================================================================
# 2. VENDOR PAYMENTS
# ======================================================================================

BILL_SPEC = {
    "ts": (["Timestamp"], "A", "date"),
    "po_date": (["Po Date", "PO_Date"], "B", "date"),
    "po_no": (["PO Number", "PO_Number", "PO No"], "C", "text"),
    "vendor": (["Vendor Name", "Vendor_Name"], "D", "text"),
    "delivery_date": (["Delivery_Date", "Delivery Date"], "E", "date"),
    "status": (["Payment Status", "Payment_Status"], "F", "text"),
    "po_amount": (["PO Amount", "PO_Amount"], "G", "num"),
    "company": (["Sister Concern Company", "Sister_Concern_Company"], "H", "text"),
    "qty": (["Total Qty", "Total_Qty"], "I", "num"),
    "item_count": (["Item Count", "Item_Count"], "J", "num"),
    "bill_no": (["Bill No", "Bill_No", "Bill No."], "K", "text"),
    "bill_date": (["Bill Date", "Bill_Date"], "L", "date"),
    "bill_amount": (["Bill Amount", "Bill_Amount"], "M", "num"),
    "freight": (["Freight Amount", "Freight_Amount"], "N", "num"),
    "loading": (["Loading Amount", "Loading_Amount"], "O", "num"),
    "due_days": (["Payment due days", "Payment due day", "Payment_due_days"], "Q", "num"),
    "paid_amount": (["Paid Amount", "Paid_Amount"], "R", "num"),
    "paid_date": (["Paid date", "Paid_Date"], "S", "date"),
}
PAID_WORDS = {"paid", "fullpaid", "fullypaid", "paymentdone", "done"}
MSME_DAYS = 45


def _norm_text(s: pd.Series) -> pd.Series:
    return s.astype(object).where(s.notna(), "").astype(str).str.lower().str.replace(r"[^a-z0-9]", "", regex=True)


def _tidy_names(s: pd.Series, blank: str) -> pd.Series:
    """One spelling per name: 'BNR INDUSTRIES' and 'BNR Industries' become the more common of the two."""
    key = party_key(s)
    common = s.groupby(key).agg(lambda x: x.value_counts().index[0] if x.notna().any() else blank)
    return key.map(common).where(key != "", blank)


def build_bills(raw: pd.DataFrame, asof: pd.Timestamp, default_days: int = 45, due_from: str = "bill_date",
                settle_pct: float = 2.0, gst_pct: float = 18.0) -> dict:
    """Bill_Details rows -> one row per vendor bill, with due date and balance.

    One bill can cover several POs: the sheet then repeats the bill number, with the amount on one row and 0 on the
    others.  Rows are grouped on vendor + bill no + financial year (bill numbers restart every April).
    """
    r, report = standardize(raw, BILL_SPEC, "Bill_Details", dayfirst=True)
    r["sheet_row"] = np.arange(len(r)) + 2
    r = r[r["vendor"].notna()].reset_index(drop=True)
    r["vendor"], r["company"] = _tidy_names(r["vendor"], "Unknown"), _tidy_names(r["company"], "Unknown")
    r["po_no"] = norm_po(r["po_no"]).replace({"NA": np.nan, "N/A": np.nan, "-": np.nan})
    for c in ["bill_amount", "paid_amount", "po_amount", "freight", "loading"]:
        r[c + "_blank"] = r[c].isna()
        r[c] = r[c].fillna(0.0)
    d = r["bill_date"].fillna(r["delivery_date"]).fillna(r["po_date"]).fillna(r["ts"])
    fy = (d.dt.year - (d.dt.month < 4)).fillna(0).astype(int).astype(str)
    bn = _norm_text(r["bill_no"])
    no_bill = bn.isin(["", "na", "nil", "none", "0"])
    r["bill_key"] = party_key(r["vendor"]) + "|" + bn + "|" + fy
    r.loc[no_bill, "bill_key"] = "row" + r["sheet_row"].astype(str)

    # the same bill entered twice with the same amount is counted once and reported
    r["repeat_entry"] = (r["bill_amount"] > 0) & r.duplicated(["bill_key", "bill_amount"], keep="first")
    paid_repeat = (r["paid_amount"] > 0) & r.duplicated(["bill_key", "paid_amount", "paid_date"], keep="first")
    r["_bill"] = r["bill_amount"].where(~r["repeat_entry"], 0.0)
    r["_paid"] = r["paid_amount"].where(~paid_repeat, 0.0)
    r["_po"] = r["po_amount"].where(r["po_no"].isna() | ~r.duplicated(["bill_key", "po_no"]), 0.0)
    r["_word_paid"] = _norm_text(r["status"]).isin(PAID_WORDS)

    # the row carrying the amount supplies the bill's date, terms and company
    lead = r.sort_values(["bill_key", "bill_amount"], ascending=[True, False], kind="stable")
    g = lead.groupby("bill_key", sort=False)
    b = g.agg(vendor=("vendor", "first"), company=("company", "first"), bill_no=("bill_no", "first"), bill_date=("bill_date", "first"),
              delivery_date=("delivery_date", "first"), po_date=("po_date", "min"), entered_on=("ts", "min"), due_days=("due_days", "first"),
              bill_amount=("_bill", "sum"), paid_amount=("_paid", "sum"), paid_date=("paid_date", "max"), po_amount=("_po", "sum"),
              freight=("freight", "sum"), loading=("loading", "sum"), pos=("po_no", "nunique"), word_paid=("_word_paid", "all"),
              bill_dates=("bill_date", "nunique"), sheet_row=("sheet_row", "first"),
              po_list=("po_no", lambda s: ", ".join(s.dropna().astype(str).unique()))).reset_index()

    b["terms_missing"] = b["due_days"].isna()
    b["due_days"] = b["due_days"].fillna(default_days)
    b["base_date"] = b[due_from].fillna(b["bill_date"]).fillna(b["delivery_date"]).fillna(b["po_date"]).fillna(b["entered_on"])
    b["bill_date"] = b["bill_date"].fillna(b["base_date"])
    b["due_date"] = (b["base_date"] + pd.to_timedelta(b["due_days"], unit="D")).dt.normalize()

    b["paid_no_amount"] = (b["paid_amount"] <= 0) & (b["bill_amount"] > 0) & (b["paid_date"].notna() | b["word_paid"])
    b.loc[b["paid_no_amount"], "paid_amount"] = b["bill_amount"]
    bal = b["bill_amount"] - b["paid_amount"]
    tiny = (b["paid_amount"] > 0) & (bal > 0) & (bal <= b["bill_amount"] * settle_pct / 100)
    b["small_balance_ignored"] = bal.where(tiny, 0.0)
    b["overpaid"] = (-bal).clip(lower=0).where(b["paid_amount"] > 0, 0.0)
    b["balance"] = bal.clip(lower=0).where(~tiny, 0.0)
    b["days_overdue"] = (asof.normalize() - b["due_date"]).dt.days.where(b["balance"] > 0)
    b["age_days"] = (asof.normalize() - b["bill_date"].dt.normalize()).dt.days
    b["state"] = np.select([b["bill_amount"] <= 0, b["balance"] <= 0, b["due_date"].isna(), b["days_overdue"] > 0, b["paid_amount"] > 0],
                           ["No amount", "Paid", "No date", "Overdue", "Part paid"], default="Not yet due")
    b["days_to_pay"] = (b["paid_date"] - b["bill_date"]).dt.days.where(b["state"] == "Paid")
    b["paid_late_by"] = (b["paid_date"].dt.normalize() - b["due_date"]).dt.days.where(b["state"] == "Paid")
    b["entry_delay_days"] = (b["entered_on"].dt.normalize() - b["bill_date"].dt.normalize()).dt.days
    b["max_expected"] = (b["po_amount"] + b["freight"] + b["loading"]) * (1 + gst_pct / 100)
    b["excess_over_po"] = (b["bill_amount"] - b["max_expected"]).where((b["po_amount"] > 0) & (b["pos"] > 0))
    b.loc[b["excess_over_po"] <= (b["max_expected"] * 0.02).clip(lower=10), "excess_over_po"] = np.nan

    checks: dict[str, pd.DataFrame] = {}
    base = ["vendor", "company", "bill_no", "bill_date", "bill_amount"]
    checks["Bill is more than its PO + GST + freight (over 2%)"] = b.loc[
        b["excess_over_po"].notna(), base + ["po_list", "po_amount", "freight", "max_expected", "excess_over_po", "state"]].sort_values("excess_over_po", ascending=False)
    checks["Same bill entered twice with the same amount (counted once)"] = r.loc[
        r["bill_key"].isin(r.loc[r["repeat_entry"], "bill_key"]) & (r["bill_amount"] > 0),
        ["sheet_row", "vendor", "bill_no", "bill_date", "po_no", "bill_amount"]]
    t = b[b["bill_amount"] >= 1000].sort_values(["vendor", "bill_amount", "bill_date"]).copy()
    pv, pa, pd_ = t["vendor"].shift(), t["bill_amount"].shift(), t["bill_date"].shift()
    near = (t["vendor"] == pv) & (t["bill_amount"] == pa) & ((t["bill_date"] - pd_).dt.days <= 10)
    t["earlier_bill_no"] = t["bill_no"].shift()
    checks["Same vendor, same amount, different bill no within 10 days"] = t.loc[near, base + ["earlier_bill_no", "state"]]
    checks["Paid more than the bill"] = b.loc[b["overpaid"] > 1, base + ["paid_amount", "overpaid", "paid_date"]]
    checks["Marked paid, but no Paid Amount (treated as fully paid)"] = b.loc[b["paid_no_amount"], base + ["paid_date"]]
    checks["Bills with no amount on any row"] = b.loc[b["bill_amount"] <= 0, ["vendor", "company", "bill_no", "bill_date", "po_list", "po_amount", "sheet_row"]]
    checks["Payment due days missing (default used)"] = b.loc[b["terms_missing"] & (b["bill_amount"] > 0), base + ["due_days", "due_date"]]
    checks["One bill carries different bill dates"] = b.loc[b["bill_dates"] > 1, base + ["po_list", "due_date"]]
    checks["Bill date is in the future"] = b.loc[b["bill_date"] >= asof.normalize() + DAY, base + ["entered_on"]]
    tv = b[~b["terms_missing"]].groupby("vendor")["due_days"].agg(lambda s: ", ".join(f"{v:g}" for v in sorted(s.unique())))
    checks["Vendor has more than one credit term"] = tv[tv.str.contains(",")].rename("due_days_used").reset_index()
    checks["Entered in the sheet more than 15 days after the bill date"] = b.loc[
        b["entry_delay_days"] > 15, base + ["entered_on", "entry_delay_days", "due_date"]].sort_values("entry_delay_days", ascending=False)
    status = r["status"].fillna("(blank)").value_counts().rename_axis("Payment Status").reset_index(name="rows")
    drop = ["bill_key", "word_paid", "bill_dates", "base_date"]
    return {"bills": b.drop(columns=drop), "checks": checks, "mapping": pd.DataFrame(report), "status_values": status}


FREQS = ["Day", "Week", "Half month", "Month"]


def _pstart(d: pd.Series, freq: str) -> pd.Series:
    d = d.dt.normalize()
    if freq == "Week":
        return d - pd.to_timedelta(d.dt.dayofweek, unit="D")
    if freq == "Half month":
        first = d - pd.to_timedelta(d.dt.day - 1, unit="D")
        return first.where(d.dt.day <= 15, first + 15 * DAY)
    if freq == "Month":
        return d - pd.to_timedelta(d.dt.day - 1, unit="D")
    return d


def _plabel(p: pd.Timestamp, freq: str) -> str:
    if freq == "Week":
        return f"{p:%d %b} – {p + 6 * DAY:%d %b %y}"
    if freq == "Half month":
        e = p + 14 * DAY if p.day == 1 else p + pd.offsets.MonthEnd(0)
        return f"{p:%d} – {e:%d %b %y}"
    return f"{p:%b %Y}" if freq == "Month" else f"{p:%a %d %b %y}"


def payment_schedule(b: pd.DataFrame, asof: pd.Timestamp, freq: str = "Week", horizon: int = 90) -> pd.DataFrame:
    """How much falls due in each period.  Overdue first, then each period to the horizon, then everything later.

    expected_new = payments likely on bills that have not arrived yet: the last 90 days of billing repeated at the
    same rate and on the same credit terms.  It is an estimate and is kept apart from the real bills.
    """
    a = asof.normalize()
    o = b[(b["balance"] > 0) & b["due_date"].notna()]
    end = a + horizon * DAY
    cal = pd.Series(pd.date_range(a, end))
    ps = _pstart(cal, freq)
    exp = np.zeros(len(cal))
    h = b[(b["bill_date"] > a - 90 * DAY) & (b["bill_date"] < a + DAY) & (b["bill_amount"] > 0)]
    lag = (h["due_date"] - h["bill_date"].dt.normalize()).dt.days.fillna(0).clip(lower=0).to_numpy()
    amt = h["bill_amount"].to_numpy(float)
    for i in range(1, len(cal)):
        exp[i] = amt[lag <= i - 1].sum() / 90
    e = pd.Series(exp).groupby(ps).sum()
    soon = o[(o["due_date"] >= a) & (o["due_date"] <= end)]
    g = soon.groupby(_pstart(soon["due_date"], freq)).agg(to_pay=("balance", "sum"), bills=("balance", "size"), vendors=("vendor", "nunique"))
    idx = pd.DatetimeIndex(sorted(ps.unique()))
    s = g.reindex(idx).fillna(0)
    s["expected_new"] = e.reindex(idx).fillna(0)
    s.insert(0, "period", [_plabel(p, freq) for p in idx])
    s = s.reset_index(drop=True)

    def edge(name, x):
        return pd.DataFrame([{"period": name, "to_pay": x["balance"].sum(), "bills": len(x), "vendors": x["vendor"].nunique(), "expected_new": 0.0}])

    s = pd.concat([edge("Overdue", o[o["due_date"] < a]), s, edge("Later", o[o["due_date"] > end])], ignore_index=True)
    s["cumulative_to_pay"] = s["to_pay"].cumsum()
    s[["bills", "vendors"]] = s[["bills", "vendors"]].astype(int)
    return s


def period_matrix(b: pd.DataFrame, asof: pd.Timestamp, freq: str, horizon: int, by: str = "vendor") -> pd.DataFrame:
    """Vendor (or company) x period, with totals; adds up to the schedule."""
    a, end = asof.normalize(), asof.normalize() + horizon * DAY
    o = b[(b["balance"] > 0) & b["due_date"].notna()].copy()
    if o.empty:
        return pd.DataFrame()
    st = _pstart(o["due_date"], freq)
    o["_p"] = [("Overdue" if d < a else "Later" if d > end else _plabel(p, freq)) for d, p in zip(o["due_date"], st)]
    order = [p for p in payment_schedule(b, asof, freq, horizon)["period"] if p in set(o["_p"])]
    m = o.pivot_table(index=by, columns="_p", values="balance", aggfunc="sum", fill_value=0.0)[order]
    m.insert(0, "Total", m.sum(axis=1))
    return m.sort_values("Total", ascending=False).reset_index()


AGE_LABELS = ["1-15", "16-30", "31-60", "61-90", "91-180", "180+"]


def overdue_ageing(b: pd.DataFrame) -> pd.DataFrame:
    o = b[b["days_overdue"] > 0].copy()
    o["bucket"] = pd.cut(o["days_overdue"], [0, 15, 30, 60, 90, 180, 1e6], labels=AGE_LABELS)
    return o.groupby("bucket", observed=False).agg(amount=("balance", "sum"), bills=("balance", "size")).reset_index()


def vendor_summary(b: pd.DataFrame, asof: pd.Timestamp) -> pd.DataFrame:
    a = asof.normalize()
    x = b[b["bill_amount"] > 0].copy()
    x["_over"] = x["balance"].where(x["days_overdue"] > 0, 0.0)
    x["_30"] = x["balance"].where((x["due_date"] >= a) & (x["due_date"] <= a + 30 * DAY), 0.0)
    x["_next"] = x["due_date"].where((x["balance"] > 0) & (x["due_date"] >= a))
    x["_y"] = x["bill_amount"].where(x["bill_date"] > a - 365 * DAY, 0.0)
    x["_w"] = x["due_days"] * x["bill_amount"]
    g = x.groupby("vendor").agg(bills=("bill_amount", "size"), billed=("bill_amount", "sum"), billed_12m=("_y", "sum"), balance=("balance", "sum"), overdue=("_over", "sum"),
                                due_next_30d=("_30", "sum"), next_due=("_next", "min"), max_days_overdue=("days_overdue", lambda v: max(v.max(), 0) if v.notna().any() else np.nan),
                                _w=("_w", "sum"), avg_days_to_pay=("days_to_pay", "mean"), avg_paid_late_by=("paid_late_by", "mean")).reset_index()
    g["credit_days"] = g["_w"] / g["billed"]
    g["share_of_purchase_%"] = g["billed"] / g["billed"].sum() * 100
    return g.drop(columns="_w").sort_values("balance", ascending=False)


def plan_payments(b: pd.DataFrame, asof: pd.Timestamp, cash: float, within: int, rule: str) -> pd.DataFrame:
    """Which bills to clear with the cash in hand.  Bills are paid whole; one that does not fit is passed over."""
    a = asof.normalize()
    x = b[(b["balance"] > 0) & (b["due_date"] <= a + within * DAY)].copy()
    x["past_45_days"] = x["age_days"] > MSME_DAYS
    if rule == "Smallest bills first (clears most bills)":
        x = x.sort_values(["balance", "due_date"])
    elif rule == "Bills older than 45 days first":
        x = x.sort_values(["past_45_days", "due_date", "balance"], ascending=[False, True, False])
    else:
        x = x.sort_values(["due_date", "balance"], ascending=[True, False])
    left, act = float(cash), []
    for v in x["balance"]:
        ok = v <= left + 1e-9
        left -= v if ok else 0
        act.append("Pay now" if ok else "Hold")
    x.insert(0, "decision", act)
    return x[["decision", "vendor", "company", "bill_no", "bill_date", "due_date", "days_overdue", "balance", "past_45_days"]]


def credit_term_gain(vs: pd.DataFrame, target_days: int) -> pd.DataFrame:
    """Cash freed for good if a vendor moves from its present terms to target_days."""
    v = vs[(vs["credit_days"] < target_days) & (vs["billed_12m"] > 0)].copy()
    v["cash_freed"] = v["billed_12m"] / 365 * (target_days - v["credit_days"])
    return v[["vendor", "billed_12m", "credit_days", "cash_freed"]].sort_values("cash_freed", ascending=False)


# ======================================================================================
# 3. FINDINGS (problems and wins)
# ======================================================================================


def _f(kind, area, title, evidence, action, logic, impact=np.nan, detail=None):
    return {"kind": kind, "area": area, "title": title, "evidence": evidence, "action": action, "logic": logic,
            "impact": float(impact) if impact is not None else np.nan, "detail": detail}


def sales_findings(d: pd.DataFrame, po_nodate: pd.DataFrame, po: pd.DataFrame, lines: pd.DataFrame, inv: pd.DataFrame,
                   per, asof: pd.Timestamp) -> list[dict]:
    """d / po_nodate: all dates (trend rules). po / lines: the sidebar date range (level rules)."""
    out: list[dict] = []
    P, W = "Problem", "Win"
    label = f"{per[0]:%d %b}–{per[1]:%d %b %y} vs {per[2]:%d %b}–{per[3]:%d %b %y}"
    cur, base = between(d, "po_date", per[0], per[1]), between(d, "po_date", per[2], per[3])
    vc, vb = cur["order_value"].sum(), base["order_value"].sum()
    if vb > 0 and vc > 0:
        ch = (vc - vb) / vb * 100
        dr = drivers(d, per)
        ev = f"{_inr(vb)} → {_inr(vc)} ({ch:+.1f}%), {label}."
        if len(dr):
            worst = dr.loc[dr["effect"].idxmin()] if ch < 0 else dr.loc[dr["effect"].idxmax()]
            ev += f" Biggest driver: {worst['driver'].lower()} ({_inr(worst['effect'])})."
        if ch <= -3:
            out.append(_f(P, "Sales", "Order value is falling", ev, "Open the Sales Drop tab and start with the top five falling clients.",
                          "Order value now minus the comparison period.", vb - vc, dr))
        elif ch >= 3:
            out.append(_f(W, "Sales", "Order value is growing", ev, "Find what the growing clients buy and offer it to similar clients.",
                          "Order value now minus the comparison period.", vc - vb, dr))
    if vb > 0:
        mv = client_moves(d, "Order value", per)
        lost = mv[mv["move"].str.startswith("Lost")]
        if len(lost):
            out.append(_f(P, "Clients", f"{count_of(len(lost), 'client')} bought last period and nothing this period",
                          f"They ordered {_inr(lost['base'].sum())} in the comparison period. Largest: {lost.iloc[0]['party']} ({_inr(lost.iloc[0]['base'])}).",
                          "Salesman to call each one this week and record the reason: price, stock, service or competitor.",
                          "Clients with orders in the comparison period and none now.", lost["base"].sum(), lost[["party", "base"]]))
        new, back = mv[mv["move"] == "New"], mv[mv["move"] == "Returned"]
        if len(new):
            out.append(_f(W, "Clients", f"{count_of(len(new), 'new client')} started buying", f"They ordered {_inr(new['current'].sum())}, {_div(new['current'].sum(), vc) * 100:.0f}% of this period's value.",
                          "Get a second order from each within their first 30 days.", "First ever PO falls in the current period.", new["current"].sum(), new[["party", "current"]].sort_values("current", ascending=False)))
        if len(back):
            out.append(_f(W, "Clients", f"{count_of(len(back), 'old client')} came back", f"They ordered {_inr(back['current'].sum())} after nothing in the comparison period.",
                          "Ask what brought them back and use it with the lost clients.", "Older client, no orders in the comparison period, orders now.", back["current"].sum(), back[["party", "current"]]))
        for col, nm in [("party", "client"), ("item", "item"), ("state", "state")]:
            c = compare(d, col, "Order value", per)
            c = c[(c["base"] > 0) & (c["change"] > 0)].sort_values("change", ascending=False)
            if len(c):
                t = c.iloc[0]
                out.append(_f(W, "Sales", f"Fastest-growing {nm}: {t[col]}", f"{_inr(t['base'])} → {_inr(t['current'])} (+{t['change_%']:.0f}%).",
                              {"party": "Protect service levels here; agree a monthly plan with them.", "item": "Keep it in stock and pitch it to clients who do not buy it yet.",
                               "state": "Repeat this state's tour plan where sales are falling."}[col],
                              f"Largest rupee gain among {nm}s that also bought in the comparison period.", t["change"], c.head(20)))
    sil = silent_clients(po_nodate, asof)
    if len(sil):
        out.append(_f(P, "Clients", f"{count_of(len(sil), 'regular client has', 'regular clients have')} gone quiet", f"Silent for at least twice their own usual ordering gap. Together they normally order {_inr(sil['monthly_value_at_risk'].sum())} a month.",
                      "Call in the order shown; these are easier to save than clients already lost.", "Days since last order ÷ the client's own median gap ≥ 2, with 3+ order days.", sil["monthly_value_at_risk"].sum(), sil))
    # ---- margin
    neg = lines[lines["has_cp"] & (lines["net_rate"] < lines["cp_unit"]) & (lines["dispatch_qty"] > 0)]
    loss = ((neg["cp_unit"] - neg["net_rate"]) * neg["dispatch_qty"])
    if len(neg):
        t = neg.assign(loss=loss).groupby(["item_code", "item"], as_index=False).agg(lines=("po_no", "count"), qty=("dispatch_qty", "sum"), loss=("loss", "sum"))
        out.append(_f(P, "Margin", f"{count_of(len(neg), 'line was', 'lines were')} dispatched below cost", f"Loss of {_inr(loss.sum())} on {_inr(neg['dispatch_value'].sum())} of sales.",
                      "Check the cost price first. If it is right, set a minimum selling rate per item and block orders under it.",
                      "(Cost per piece − net rate) × dispatched qty, where cost is higher.", loss.sum(), t.sort_values("loss", ascending=False)))
    m = lines[(lines["gross_value"] > 0) & lines["item_code"].notna()].copy()
    m["n"] = m.groupby("item_code")["disc"].transform("size")
    m["usual_disc"] = m.groupby("item_code")["disc"].transform("median")
    m = m[(m["n"] >= 5) & (m["disc"] > m["usual_disc"] + 0.5)]
    if len(m):
        m["extra_discount"] = m["gross_value"] * (m["disc"] - m["usual_disc"]) / 100
        t = m.groupby("party", as_index=False).agg(lines=("po_no", "count"), avg_disc=("disc", "mean"), usual_disc=("usual_disc", "mean"), extra_discount=("extra_discount", "sum"))
        out.append(_f(P, "Margin", "Some clients get more discount than others on the same item", f"{_inr(m['extra_discount'].sum())} given above each item's usual discount, across {m['party'].nunique()} clients.",
                      "Set discount slabs by yearly volume; anything above the slab needs approval.", "List value × (discount − the item's median discount), items with 5+ lines.",
                      m["extra_discount"].sum(), t.sort_values("extra_discount", ascending=False)))
    R, G = lines["rev_cp_dispatched"].sum(), lines["gp_dispatched"].sum()
    if R > 0:
        c = lines.groupby("category").agg(sales=("rev_cp_dispatched", "sum"), gp=("gp_dispatched", "sum")).reset_index()
        c = c[c["sales"] > R * 0.02]
        c["gp_%"] = c["gp"] / c["sales"] * 100
        if len(c) >= 2:
            t = c.loc[c["gp_%"].idxmax()]
            out.append(_f(W, "Margin", f"Best-margin category: {t['category']}", f"{t['gp_%']:.1f}% gross profit against {G / R * 100:.1f}% overall, on {_inr(t['sales'])} of sales.",
                          "Give salesmen an incentive on this category.", "Gross profit ÷ net sales, categories above 2% of sales.", t["gp"], c.sort_values("gp_%", ascending=False)))
    # ---- fulfilment
    late = po[(po["pending_value"] > 0) & (po["planned_dispatch"].dt.normalize() < asof.normalize())]
    if len(late):
        out.append(_f(P, "Fulfilment", f"{count_of(len(late), 'PO is', 'POs are')} past the planned date and still pending", f"{_inr(late['pending_value'].sum())} of goods already sold but not sent.",
                      "Dispatch or cancel each one. This is the quickest turnover to recover, as the order is already in hand.",
                      "Pending value of POs with planned dispatch before the as-of date.", late["pending_value"].sum(),
                      late[["po_no", "party", "planned_dispatch", "pending_value", "status"]].sort_values("pending_value", ascending=False)))
    sh = inv[inv["shortage_vs_pending"] > 0].copy()
    if len(sh):
        pv = lines.groupby("item_code").agg(q=("pending_qty", "sum"), v=("pending_value", "sum"))
        rate = sh["code"].map(pv["v"] / pv["q"].where(pv["q"] > 0))
        sh["blocked_value"] = sh["shortage_vs_pending"] * rate
        out.append(_f(P, "Stock", f"{count_of(len(sh), 'item does', 'items do')} not have enough stock for pending orders", f"About {_inr(sh['blocked_value'].sum())} of orders cannot be sent until stock comes.",
                      "Buy or make these before anything else.", "(Pending qty − stock) × average net rate.", sh["blocked_value"].sum(),
                      sh[["code", "item", "stock", "pending_qty", "shortage_vs_pending", "blocked_value"]].sort_values("blocked_value", ascending=False)))
    keep = _div(lines["order_value"].sum(), lines["gross_value"].sum())
    ov = inv[inv["status"].str.startswith("Overstock")].copy()
    if len(ov) and keep == keep:
        ov["excess_value"] = (ov["stock"] - 3 * ov["msl"]) * ov["mrp"] * keep
        out.append(_f(P, "Stock", f"{count_of(len(ov), 'item is', 'items are')} overstocked", f"{_inr(ov['excess_value'].sum())} (at average selling rate) is tied up above 3 × MSL.",
                      "Stop reordering and clear through a bundle or scheme.", "(Stock − 3 × MSL) × MRP × average share kept after discount.", ov["excess_value"].sum(),
                      ov[["code", "item", "stock", "msl", "excess_value"]].sort_values("excess_value", ascending=False)))
    ot_c = pd.to_numeric(between(po_nodate, "po_date", per[0], per[1])["on_time"], errors="coerce").dropna()
    ot_b = pd.to_numeric(between(po_nodate, "po_date", per[2], per[3])["on_time"], errors="coerce").dropna()
    if len(ot_c) >= 10 and len(ot_b) >= 10:
        a, b = ot_c.mean() * 100, ot_b.mean() * 100
        ev = f"{b:.0f}% → {a:.0f}% of POs dispatched by the planned date, {label}."
        if a >= b + 3:
            out.append(_f(W, "Fulfilment", "On-time dispatch improved", ev, "Tell clients; it is a selling point.", "Share of POs with dispatch ≤ planned date."))
        elif a < 80 or a <= b - 3:
            out.append(_f(P, "Fulfilment", "On-time dispatch is weak", ev, "See Lead time & On-time for the slowest stage, then promise dates you can keep.",
                          "Under 80%, or down 3 points or more. Overdue undispatched POs count as late."))
    # ---- cash and concentration
    ni = po[po["dispatch_date"].notna() & ~po["invoiced"]]
    if len(ni):
        out.append(_f(P, "Cash", f"{count_of(len(ni), 'dispatched PO has', 'dispatched POs have')} no invoice", f"{_inr(ni['dispatch_value'].sum())} dispatched and not billed in Sales_Data.", "Invoice the same day as dispatch.",
                      "Dispatch date present, invoice no and amount blank.", ni["dispatch_value"].sum(), ni[["po_no", "party", "dispatch_date", "dispatch_value"]].sort_values("dispatch_value", ascending=False)))
    s = po.groupby("party")["order_value"].sum().sort_values(ascending=False)
    if len(s) > 10 and s.sum() > 0:
        t5 = s.head(5).sum() / s.sum() * 100
        if t5 >= 40:
            out.append(_f(P, "Clients", f"Five clients bring {t5:.0f}% of orders", f"The largest is {s.index[0]} at {s.iloc[0] / s.sum() * 100:.0f}%.", "Grow the next 20 clients so one loss does not hurt.",
                          "Top five clients' share is 40% or more.", s.head(5).sum(), s.head(20).rename("order_value").reset_index()))
        elif t5 <= 25:
            out.append(_f(W, "Clients", "Sales are well spread", f"The top five clients are only {t5:.0f}% of orders.", "Keep it this way as large accounts grow.", "Top five clients' share is 25% or less."))
    pc = po_nodate.groupby("party").agg(pos=("po_no", "nunique"), first=("po_date", "min"), value=("order_value", "sum"))
    one = pc[(pc["pos"] == 1) & (pc["first"] < asof - 60 * DAY)]
    if len(one):
        out.append(_f(P, "Clients", f"{count_of(len(one), 'client')} ordered once and never again", f"That is {len(one) / len(pc) * 100:.0f}% of all buying clients; their single orders were worth {_inr(one['value'].sum())}.",
                      "Follow up at day 15 and day 30 after every first order.", "One PO ever, more than 60 days ago.", one["value"].sum(), one.sort_values("value", ascending=False).reset_index()))
    return out


def vendor_findings(res: dict, asof: pd.Timestamp, weekly_invoiced: float = np.nan) -> list[dict]:
    b, ck = res["bills"], res["checks"]
    out: list[dict] = []
    P, W, A = "Problem", "Win", "Vendor payments"
    a = asof.normalize()
    o = b[b["balance"] > 0]
    show = ["vendor", "company", "bill_no", "bill_date", "due_date", "days_overdue", "balance"]
    old = o[o["days_overdue"] > 180]
    if len(old):
        out.append(_f(P, A, f"{count_of(len(old), 'bill looks', 'bills look')} unpaid for over 180 days past due", f"{_inr(old['balance'].sum())}. Many may be paid already, with Paid Amount never filled in.",
                      "Match these with the vendor ledgers first. Until then every overdue figure here may be too high.", "Balance left, more than 180 days past due.", old["balance"].sum(), old[show].sort_values("days_overdue", ascending=False)))
    ov = o[(o["days_overdue"] > 0) & (o["days_overdue"] <= 180)]
    if len(ov):
        t = ov.groupby("vendor")["balance"].sum().sort_values(ascending=False)
        out.append(_f(P, A, f"{count_of(len(ov), 'vendor bill is', 'vendor bills are')} overdue", f"{_inr(ov['balance'].sum())} to {count_of(ov['vendor'].nunique(), 'vendor')}. Largest: {t.index[0]} ({_inr(t.iloc[0])}).",
                      "Use the payment planner to choose what to clear with the cash in hand.", "Due date before the as-of date, up to 180 days.", ov["balance"].sum(), ov[show].sort_values("days_overdue", ascending=False)))
    elif len(b) and not len(old):
        out.append(_f(W, A, "No vendor bill is overdue", "Every open bill is within its credit period.", "Use this record to ask for longer credit or a better rate.", "No balance past its due date."))
    s = payment_schedule(b, asof, "Week", 56)
    wk = s.iloc[1:-1]
    if len(wk) and wk["to_pay"].sum() > 0:
        top = wk.loc[wk["to_pay"].idxmax()]
        avg = wk["to_pay"].mean()
        if top["to_pay"] > 1.75 * avg:
            out.append(_f(P, A, f"Payment peak in the week {top['period']}", f"{_inr(top['to_pay'])} falls due, {top['to_pay'] / avg:.1f} times the average week in the next 8.",
                          "Keep cash aside now, or ask one or two large vendors to move a week.", "Largest week in the next 8 is over 1.75 × their average.", top["to_pay"], wk[["period", "to_pay", "bills", "vendors"]]))
    d30 = o.loc[(o["due_date"] >= a) & (o["due_date"] <= a + 30 * DAY), "balance"].sum()
    if weekly_invoiced == weekly_invoiced and weekly_invoiced > 0 and d30 > 0:
        r = d30 / (weekly_invoiced * 30 / 7) * 100
        out.append(_f(P if r > 70 else W, A, f"Vendor dues for the next 30 days equal {r:.0f}% of a usual month's invoicing",
                      f"{_inr(d30)} due, against about {_inr(weekly_invoiced * 30 / 7)} invoiced to clients in 30 days.", "Compare with actual client collections; those are not in these sheets.",
                      "Bills due in 30 days ÷ average client invoicing of the last 90 days. A problem above 70%.", d30))
    late45 = o[o["age_days"] > MSME_DAYS]
    if len(late45):
        out.append(_f(P, A, f"{count_of(len(late45), 'unpaid bill is', 'unpaid bills are')} more than 45 days old", f"{_inr(late45['balance'].sum())}. For registered micro and small vendors, 45 days is the legal limit even if 60 or 90 is agreed (15 days without a written agreement).",
                      "Ask each vendor for the Udyam certificate, pay the micro and small ones first, and check the tax effect with your CA before 31 March.",
                      "As-of date minus bill date is over 45. The sheet does not say which vendors are micro or small, so this is the upper limit.", late45["balance"].sum(), late45[show + ["age_days"]].sort_values("age_days", ascending=False)))
    k = ck["Bill is more than its PO + GST + freight (over 2%)"]
    if len(k):
        out.append(_f(P, A, f"{count_of(len(k), 'bill is', 'bills are')} higher than their PO allows", f"{_inr(k['excess_over_po'].sum())} above PO + GST + freight. Largest: {k.iloc[0]['vendor']}, bill {k.iloc[0]['bill_no']} ({_inr(k.iloc[0]['excess_over_po'])}).",
                      "Hold the excess until purchase confirms the rate and quantity.", "Bill − (PO amount + freight + loading) × (1 + GST), when over 2%. Assumes PO amounts are before GST.", k["excess_over_po"].sum(), k))
    k = ck["Same vendor, same amount, different bill no within 10 days"]
    if len(k):
        out.append(_f(P, A, f"{count_of(len(k), 'possible double bill')}", "Same vendor and same amount within 10 days, under a different bill number.", "Compare the two bill images before paying.",
                      "Exact amount match, ₹1,000 and above.", k["bill_amount"].sum(), k))
    k = ck["Paid more than the bill"]
    if len(k):
        out.append(_f(P, A, f"{count_of(len(k), 'bill was', 'bills were')} overpaid", f"{_inr(k['overpaid'].sum())} paid above the bill amount.", "Adjust against the next bill from the same vendor.", "Paid Amount − Bill Amount.", k["overpaid"].sum(), k))
    k = ck["Entered in the sheet more than 15 days after the bill date"]
    if len(k) and len(b):
        out.append(_f(P, A, f"{count_of(len(k), 'bill was', 'bills were')} entered over 15 days late", f"{len(k) / len(b) * 100:.0f}% of bills; the slowest took {k['entry_delay_days'].max():.0f} days. Until entered, they are missing from the payment plan.",
                      "Enter bills on the day the goods arrive.", "Timestamp minus bill date.", np.nan, k))
    pdx = b[b["paid_late_by"].notna()]
    if len(pdx) >= 5:
        early = pdx[pdx["paid_late_by"] < -7]
        if len(early):
            out.append(_f(P, A, f"{count_of(len(early), 'bill was', 'bills were')} paid more than a week early", f"{_inr(early['paid_amount'].sum())} left the bank {-early['paid_late_by'].mean():.0f} days early on average.",
                          "Pay on the due date, or ask for a cash discount when paying early.", "Due date minus paid date is over 7 days.", early["paid_amount"].sum(),
                          early[["vendor", "bill_no", "due_date", "paid_date", "paid_late_by", "paid_amount"]].sort_values("paid_late_by")))
        ok = (pdx["paid_late_by"] <= 0).mean() * 100
        if ok >= 80:
            out.append(_f(W, A, f"{ok:.0f}% of paid bills were paid on time", f"Based on {len(pdx)} bills with a paid date.", "Use this to negotiate rates and longer credit.", "Paid date ≤ due date."))
    v = vendor_summary(b, asof)
    if len(v) > 10:
        t = v.sort_values("billed", ascending=False)
        t5 = t["share_of_purchase_%"].head(5).sum()
        if t5 >= 50:
            out.append(_f(P, A, f"Five vendors supply {t5:.0f}% of purchases", f"The largest is {t.iloc[0]['vendor']} at {t.iloc[0]['share_of_purchase_%']:.0f}%.", "Keep a second source ready for each, and use the volume to negotiate.",
                          "Top five vendors' share of billed value is 50% or more.", np.nan, t[["vendor", "billed", "share_of_purchase_%"]].head(20)))
    return out
