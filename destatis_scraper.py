#!/usr/bin/env python3
"""
Destatis GENESIS Scraper
Fetches a Destatis table by its 5-digit statistic number and generates
a management summary using the Claude API.

Usage:
    python destatis_scraper.py 61111
    python destatis_scraper.py          # prompts interactively

Requirements:
    pip install requests anthropic pandas tabulate python-dotenv

Authentication:
    Set ANTHROPIC_API_KEY in your environment or in a .env file.
    GENESIS credentials default to the public guest account (GAST/GAST).
    Override with GENESIS_USER and GENESIS_PASS environment variables.
"""

import os
import sys
import io
import json
import argparse
import textwrap
from datetime import datetime
from typing import Optional

import requests
import pandas as pd
import anthropic

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv is optional

GENESIS_BASE = "https://www-genesis.destatis.de/genesisWS/rest/2020"
GENESIS_USER = os.getenv("GENESIS_USER", "GAST")
GENESIS_PASS = os.getenv("GENESIS_PASS", "GAST")
ANTHROPIC_MODEL = "claude-sonnet-4-6"

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "DestatisScraper/1.0 (python-requests)",
    "Accept": "application/json",
})


# ---------------------------------------------------------------------------
# GENESIS API helpers
# ---------------------------------------------------------------------------

def _get(path: str, params: dict) -> dict:
    """Call a GENESIS REST endpoint and return parsed JSON."""
    params = {"username": GENESIS_USER, "password": GENESIS_PASS, "language": "de", **params}
    url = f"{GENESIS_BASE}/{path}"
    resp = SESSION.get(url, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


def find_tables(stat_number: str, max_results: int = 20) -> list[dict]:
    """
    Search GENESIS for tables belonging to the given 5-digit statistic number.
    Returns a list of table metadata dicts with keys Code, Content, Time.
    """
    data = _get("find/find", {
        "query": stat_number,
        "category": "tables",
        "pagelength": max_results,
    })

    status = data.get("Status", {})
    if status.get("Code", -1) != 0:
        raise RuntimeError(
            f"GENESIS API error: {status.get('Content', 'unknown error')}"
        )

    tables = data.get("List", [])
    # Keep only tables whose code starts with the statistic number
    return [t for t in tables if t.get("Code", "").startswith(stat_number)]


def get_table_metadata(table_code: str) -> dict:
    """Return metadata for a single table (title, variables, period, …)."""
    data = _get("metadata/table", {"name": table_code, "area": "all"})
    return data


def download_table_csv(table_code: str) -> str:
    """
    Download the flat-file CSV (ffcsv) for the table.
    Returns the raw CSV text.
    """
    params = {
        "username": GENESIS_USER,
        "password": GENESIS_PASS,
        "name": table_code,
        "area": "all",
        "compress": "false",
        "transpose": "false",
        "format": "ffcsv",
        "language": "de",
    }
    url = f"{GENESIS_BASE}/data/tablefile"
    resp = SESSION.get(url, params=params, timeout=60)
    resp.raise_for_status()
    return resp.text


def parse_ffcsv(csv_text: str) -> tuple[str, pd.DataFrame]:
    """
    Parse a GENESIS flat-file CSV.
    The first few lines are header metadata (starting with ';'), the rest is data.
    Returns (header_block, dataframe).
    """
    lines = csv_text.splitlines()

    # Separate metadata header from data rows
    header_lines = [l for l in lines if l.startswith(";")]
    data_lines   = [l for l in lines if not l.startswith(";") and l.strip()]

    header_block = "\n".join(header_lines)

    if not data_lines:
        return header_block, pd.DataFrame()

    data_text = "\n".join(data_lines)
    df = pd.read_csv(
        io.StringIO(data_text),
        sep=";",
        decimal=",",
        thousands=".",
        encoding="utf-8",
        on_bad_lines="skip",
    )
    # Drop entirely empty columns
    df.dropna(axis=1, how="all", inplace=True)

    return header_block, df


# ---------------------------------------------------------------------------
# Claude analysis
# ---------------------------------------------------------------------------

def build_analysis_prompt(
    stat_number: str,
    table_code: str,
    table_title: str,
    header_block: str,
    df: pd.DataFrame,
) -> str:
    """Compose the prompt for Claude."""

    # Build a compact text representation of the data
    n_rows, n_cols = df.shape
    sample = df.tail(min(50, n_rows))  # last 50 rows = most recent data

    try:
        from tabulate import tabulate
        table_str = tabulate(sample, headers="keys", tablefmt="pipe", showindex=False)
    except ImportError:
        table_str = sample.to_string(index=False)

    stats_summary = []
    for col in df.select_dtypes(include="number").columns:
        stats_summary.append(
            f"  {col}: min={df[col].min():.2f}, max={df[col].max():.2f}, "
            f"aktuellster Wert={df[col].dropna().iloc[-1]:.2f}"
        )
    stats_text = "\n".join(stats_summary) if stats_summary else "(keine numerischen Spalten)"

    return textwrap.dedent(f"""
        Du analysierst eine Statistik des Statistischen Bundesamts Deutschland (Destatis).

        ## Metadaten
        - Statistiknummer: {stat_number}
        - Tabellencode: {table_code}
        - Tabellentitel: {table_title}
        - Anzahl Zeilen: {n_rows}, Spalten: {n_cols}

        ## GENESIS-Header (Quellinformationen)
        {header_block[:800]}

        ## Statistische Kennzahlen (numerische Spalten)
        {stats_text}

        ## Aktuelle Daten (letzte {len(sample)} Einträge)
        {table_str[:4000]}

        ---

        Erstelle eine prägnante **Management Summary** auf Deutsch mit folgender Struktur:

        ### 1. Thema & Quelle
        Was misst diese Statistik? Welcher Bereich der deutschen Volkswirtschaft/Gesellschaft wird abgebildet?

        ### 2. Zeitraum & Aktualität
        Welchen Zeitraum decken die Daten ab, wie aktuell sind sie?

        ### 3. Wichtigste Befunde
        3–5 konkrete Erkenntnisse mit Zahlen. Trends, auffällige Entwicklungen, Höchst-/Tiefstwerte.

        ### 4. Interpretation & Einordnung
        Was bedeuten diese Zahlen im wirtschaftlichen oder gesellschaftlichen Kontext?

        ### 5. Handlungsrelevanz
        Welche Entscheidungen oder Maßnahmen könnten sich auf Basis dieser Daten aufdrängen?

        Halte die Summary knapp (max. 400 Wörter), klar und entscheidungsrelevant.
        Verwende keine Markdown-Tabellen – nur Fließtext und Aufzählungen.
    """).strip()


def generate_summary(
    stat_number: str,
    table_code: str,
    table_title: str,
    header_block: str,
    df: pd.DataFrame,
) -> str:
    """Call Claude API to produce the management summary."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "ANTHROPIC_API_KEY ist nicht gesetzt. "
            "Bitte in .env oder als Umgebungsvariable definieren."
        )

    client = anthropic.Anthropic(api_key=api_key)
    prompt = build_analysis_prompt(stat_number, table_code, table_title, header_block, df)

    message = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=1500,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def print_separator(char: str = "─", width: int = 70):
    print(char * width)


def print_table_list(tables: list[dict]):
    print_separator()
    print(f"  Gefundene Tabellen ({len(tables)}):")
    print_separator()
    for t in tables:
        code    = t.get("Code", "?")
        content = t.get("Content", "?")
        time    = t.get("Time", "?")
        print(f"  [{code}]  {content}  ({time})")
    print_separator()


def pick_table(tables: list[dict]) -> dict:
    """If multiple tables found, let the user pick one; otherwise use the only one."""
    if len(tables) == 1:
        return tables[0]

    print_table_list(tables)
    while True:
        choice = input(
            "\nWelche Tabelle soll analysiert werden? "
            "(Code eingeben, z.B. 61111-0001, oder ENTER für erste): "
        ).strip()
        if not choice:
            return tables[0]
        matches = [t for t in tables if t["Code"] == choice]
        if matches:
            return matches[0]
        print(f"  Code '{choice}' nicht gefunden. Bitte erneut versuchen.")


def save_csv(table_code: str, csv_text: str):
    """Optionally save raw CSV to disk."""
    filename = f"{table_code.replace('-', '_')}_{datetime.now().strftime('%Y%m%d')}.csv"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(csv_text)
    return filename


# ---------------------------------------------------------------------------
# Main flow
# ---------------------------------------------------------------------------

def run(stat_number: str, save: bool = False, table_code: Optional[str] = None):
    stat_number = stat_number.strip()
    if len(stat_number) != 5 or not stat_number.isdigit():
        print(f"Fehler: '{stat_number}' ist keine gültige 5-stellige Statistiknummer.")
        sys.exit(1)

    print(f"\nSuche Tabellen für Statistik {stat_number} in GENESIS-Online …")

    # --- 1. Find tables ---
    if table_code:
        tables = [{"Code": table_code, "Content": table_code, "Time": ""}]
    else:
        tables = find_tables(stat_number)

    if not tables:
        print(
            f"Keine Tabellen für Statistiknummer {stat_number} gefunden.\n"
            "Prüfe, ob die Nummer korrekt ist (z.B. 61111 für Verbraucherpreisindex)."
        )
        sys.exit(1)

    # --- 2. Select table ---
    selected = pick_table(tables)
    code    = selected["Code"]
    title   = selected.get("Content", code)
    print(f"\nLade Tabelle: {code} – {title}")

    # --- 3. Download CSV ---
    print("Lade Daten …")
    csv_text = download_table_csv(code)

    if save:
        fname = save_csv(code, csv_text)
        print(f"CSV gespeichert als: {fname}")

    # --- 4. Parse ---
    header_block, df = parse_ffcsv(csv_text)
    if df.empty:
        print("Warnung: Tabelle enthält keine auswertbaren Daten.")
        sys.exit(1)

    print(f"Daten geladen: {df.shape[0]} Zeilen × {df.shape[1]} Spalten")

    # --- 5. Analyse mit Claude ---
    print("\nAnalysiere Daten mit Claude …")
    summary = generate_summary(stat_number, code, title, header_block, df)

    # --- 6. Output ---
    print()
    print_separator("═")
    print(f"  MANAGEMENT SUMMARY  ·  Statistik {stat_number}  ·  Tabelle {code}")
    print_separator("═")
    print()
    print(summary)
    print()
    print_separator()
    print(f"  Quelle: Destatis GENESIS-Online | Stand: {datetime.now().strftime('%d.%m.%Y')}")
    print_separator()


def main():
    parser = argparse.ArgumentParser(
        description="Destatis GENESIS Scraper – Management Summary per Statistiknummer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
            Beispiele:
              python destatis_scraper.py 61111          Verbraucherpreisindex
              python destatis_scraper.py 23111          Bevölkerungsstand
              python destatis_scraper.py 73111 --save   Außenhandel, CSV speichern
              python destatis_scraper.py 61111 --table 61111-0002  Bestimmte Tabelle
        """),
    )
    parser.add_argument(
        "stat_number",
        nargs="?",
        help="5-stellige Statistiknummer (z.B. 61111)",
    )
    parser.add_argument(
        "--table", "-t",
        dest="table_code",
        help="Direkt einen Tabellencode angeben (z.B. 61111-0001)",
    )
    parser.add_argument(
        "--save", "-s",
        action="store_true",
        help="Rohdaten als CSV-Datei speichern",
    )
    args = parser.parse_args()

    stat = args.stat_number
    if not stat:
        stat = input("Statistiknummer (5 Stellen, z.B. 61111): ").strip()

    run(stat, save=args.save, table_code=args.table_code)


if __name__ == "__main__":
    main()
