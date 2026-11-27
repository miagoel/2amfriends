import re
from pathlib import Path
import networkx as nx
import pandas as pd

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent      # <repo>/common
REPO_ROOT = BASE_DIR.parent                            # <repo>
DATA_DIR = BASE_DIR / "data_processed"
OUTPUT_DIR = REPO_ROOT / "figure"
DATA_PATH = DATA_DIR / "clean_data.csv"

ROOT_ID = "ORIGIN"
ROLL_RE = re.compile(r"\b[A-Za-z]{2}\d{2}[A-Za-z0-9]{3,4}\b")

BATCH_COLORS = {
    "Origin": "#000000",
    "Batch 2018": "#8C564B",
    "Batch 2021": "#7F7F7F",
    "Batch 2022": "#E41A1C",
    "Batch 2023": "#1E88E5",
    "Batch 2024": "#43A047",
    "Batch 2025": "#8E24AA",
    "Batch 2026": "#FB8C00",
    "Other / External": "#78909C",
}

POR_PATTERNS = {
    "ecell": r"e[\s\-]*cell", "shaastra": r"shaastra", "evolve": r"evolve",
    "saarang": r"saarang", "igem": r"igem", "ibot": r"ibot", "cfi": r"\bcfi\b",
    "avanti": r"avanti", "mitr": r"mitr", "wgc": r"wgc", "quiz": r"quiz|\bqc\b",
    "biotech": r"biotech", "anveshak": r"anveshak", "t5e": r"t5e",
    "oratory": r"oratory", "envisage": r"envisage", "placement": r"placement",
    "tensors": r"tensors", "drama": r"drama", "saathi": r"saathi",
    "case": r"case\s+(club|guild)", "finance": r"finance\s+club",
    "programming": r"programming\s+club"
}

def parse_roll(val):
    if pd.isna(val): return None
    text = str(val).strip().upper()
    return ROOT_ID if text == ROOT_ID else (ROLL_RE.search(text).group(0) if ROLL_RE.search(text) else None)

def parse_all_rolls(val):
    if pd.isna(val): return []
    return [r for r in ROLL_RE.findall(str(val).upper()) if r != ROOT_ID]

def get_batch(roll):
    if roll == ROOT_ID: return "Origin"
    m = re.match(r"^[A-Z]{2}(\d{2})", str(roll))
    return f"Batch 20{m.group(1)}" if m else "Other / External"

def get_dept(roll):
    return roll[:2] if len(roll) >= 2 else "Unknown"

def get_degree(roll):
    prog_map = {"B": "B.Tech/Dual", "M": "M.Tech", "S": "M.S. Research", "D": "Ph.D."}
    return prog_map.get(roll[4], "Other") if len(roll) > 4 else "Other"

def extract_pors(text):
    if pd.isna(text): return set()
    low = str(text).lower()
    return {k for k, pat in POR_PATTERNS.items() if re.search(pat, low)}

NON_HOSTELS = {"day scholar", "multi", "none", "-"}
MESS_UNKNOWN_KEYS = ("no mess", "messless", "multi", "change", "home", "food court")

def normalize_hostels(x):
    """Split, strip a trailing 'Hostel', title-case; drop non-hostel entries (Day Scholar, Multi)."""
    out = []
    for h in re.split(r"[,/]", str(x)):
        h = re.sub(r"\s+hostel$", "", h.strip(), flags=re.I)
        if h and h.lower() not in NON_HOSTELS:
            out.append(h.title())
    return out

def normalize_mess(x):
    """Keep the full mess name (Himalaya and Vindhya are different messes); drop '(LLP)' tags;
    non-answers become 'Unknown'."""
    s = re.sub(r"\(.*?\)", "", str(x)).strip().lower()
    s = re.sub(r"\s+", " ", s)
    if s in ("", "-", "ds", "unknown") or any(k in s for k in MESS_UNKNOWN_KEYS):
        return "Unknown"
    if s.startswith("protein"):
        s = "protein"
    return s.title()

def load_data():
    df = pd.read_csv(DATA_PATH)
    df["ID"] = df["Roll number"].apply(parse_roll)
    df["Referrer_ID"] = df["Who referred you (give their roll number)"].apply(parse_roll)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.dropna(subset=["ID"]).sort_values("Timestamp").drop_duplicates(subset=["ID"], keep="first")
    
    # Enrich demographic compartments directly on the dataframe
    df["batch"] = df["ID"].apply(get_batch)
    df["dept"] = df["ID"].apply(get_dept)
    df["degree"] = df["ID"].apply(get_degree)
    df["por_set"] = df["What PoRs have you held"].apply(extract_pors)
    df["hostels"] = df["Which hostels have you stayed in?"].fillna("").apply(normalize_hostels)
    df["mess"] = df["Which mess do you usually register for?"].fillna("Unknown").apply(normalize_mess)
    df["timestamp"] = df["Timestamp"]
    return df

def build_graphs(df=None):
    """Returns cleaned DataFrame, Referral DiGraph, and Friendship DiGraph."""
    if df is None:
        df = load_data()

    G_ref = nx.DiGraph()
    G_friend = nx.DiGraph()
    friend_cols = [c for c in df.columns if "Top 3 friends" in c or "more close friends" in c]

    for _, r in df[df["ID"] != ROOT_ID].iterrows():
        u = r["ID"]
        meta = {
            "name": str(r.get("Your Name?", u)).strip(),
            "batch": r["batch"],
            "dept": r["dept"],
            "degree": r["degree"],
            "pors": str(r.get("What PoRs have you held", "")).strip().replace("\n", ", ") or "None",
            "hostels_str": ", ".join(r["hostels"]),
            "mess": r["mess"],
            "timestamp": str(r["timestamp"]),
            "respondent": True,
        }
        G_ref.add_node(u, **meta)
        G_friend.add_node(u, **meta)

        # Referral Edge
        src = r["Referrer_ID"]
        if pd.notna(src) and src != u:
            if not G_ref.has_node(src):
                G_ref.add_node(src, name=src, batch=get_batch(src), respondent=False)
            G_ref.add_edge(src, u, timestamp=str(r["timestamp"]))

        # Friendship Edges
        friends = set()
        for c in friend_cols:
            friends.update(parse_all_rolls(r[c]))
        for v in friends:
            if v != u:
                if not G_friend.has_node(v):
                    G_friend.add_node(v, name=v, batch=get_batch(v), dept=get_dept(v), degree=get_degree(v), respondent=False)
                G_friend.add_edge(u, v)

    return df, G_ref, G_friend