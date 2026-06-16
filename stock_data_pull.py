#!/usr/bin/env python3
import sys
from datetime import date, timedelta
import yfinance as yf

HELP_TEXT = """\
Usage: stock_data_pull.py -s SYMBOL -i[UNIT] INTERVAL

Arguments:
  -h, --help           Show this help message and exit
  -s SYMBOL            Required. The stock ticker symbol (e.g. NVDA, AAPL)
  -i[UNIT] INTERVAL    Required. Lookback interval with optional unit suffix:
                         -i  or -iy  INTERVAL   Years (default)
                         -im INTERVAL            Months
                         -id INTERVAL            Days

Examples:
  python stock_data_pull.py -s NVDA -i 5        # Last 5 years of NVDA
  python stock_data_pull.py -s NVDA -im 6       # Last 6 months of NVDA
  python stock_data_pull.py -s AAPL -iy 2       # Last 2 years of AAPL
  python stock_data_pull.py -s TSLA -id 30      # Last 30 days of TSLA
"""


def parse_args(argv):
    symbol = None
    interval = None
    unit = "y"

    args = argv[1:]

    if not args or "-h" in args or "--help" in args:
        print(HELP_TEXT)
        sys.exit(0)

    i = 0
    while i < len(args):
        arg = args[i]

        if arg == "-s":
            if i + 1 >= len(args):
                sys.exit("Error: -s requires a stock symbol argument.")
            symbol = args[i + 1].upper()
            i += 2

        elif arg.startswith("-i"):
            suffix = arg[2:]
            if suffix in ("y", "m", "d"):
                unit = suffix
            elif suffix != "":
                sys.exit(f"Error: unknown flag '{arg}'. Valid units: -i / -iy, -im, -id.")

            if i + 1 >= len(args):
                sys.exit(f"Error: '{arg}' requires an integer interval.")
            try:
                interval = int(args[i + 1])
            except ValueError:
                sys.exit(f"Error: interval must be an integer, got '{args[i + 1]}'.")
            if interval <= 0:
                sys.exit("Error: interval must be a positive integer.")
            i += 2

        else:
            sys.exit(f"Error: unknown argument '{arg}'. Use -h for help.")

    if not symbol:
        sys.exit("Error: -s SYMBOL is required.")
    if interval is None:
        sys.exit("Error: -i INTERVAL is required.")

    return symbol, interval, unit


def compute_date_range(interval, unit):
    end = date.today()
    if unit == "y":
        start = end.replace(year=end.year - interval)
    elif unit == "m":
        total_months = end.year * 12 + end.month - 1 - interval
        year, month = divmod(total_months, 12)
        start = end.replace(year=year, month=month + 1)
    elif unit == "d":
        start = end - timedelta(days=interval)
    return start, end


def main():
    symbol, interval, unit = parse_args(sys.argv)
    start, end = compute_date_range(interval, unit)

    unit_label = {"y": "year(s)", "m": "month(s)", "d": "day(s)"}[unit]
    print(f"Pulling daily stock data for {symbol} — last {interval} {unit_label}")
    print(f"Date range: {start} → {end}\n")

    ticker = yf.Ticker(symbol)
    df = ticker.history(start=start.isoformat(), end=end.isoformat(), interval="1d")

    if df.empty:
        sys.exit(f"No data returned for symbol '{symbol}'. Check the ticker and date range.")

    print(df.to_string())

    output_file = f"{symbol}_{start}_{end}.csv"
    df.to_csv(output_file)
    print(f"\nData saved to {output_file}")


if __name__ == "__main__":
    main()
