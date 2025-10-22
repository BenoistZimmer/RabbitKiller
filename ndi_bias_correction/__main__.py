import argparse
from .action_feed import action_feed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NDI Bias Correction - CSV ingestion and training")
    parser.add_argument(
        "action",
        choices=["feed"],
        help="Action to perform: feed (ingest CSV files)"
    )
    parser.add_argument(
        "--csv-pattern",
        default="*Plate Test Result*.csv",
        help="Glob pattern for CSV files (e.g., 'xxx*.csv')"
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Process files once and exit (instead of continuous monitoring)"
    )
    parser.add_argument(
        "--debounce",
        type=float,
        default=0.5,
        help="Seconds to wait after file detection before processing (default: 0.5)"
    )
    
    args = parser.parse_args()
    
    if args.action == "feed":
        action_feed(
            csv_pattern=args.csv_pattern,
            watch_mode=not args.once,
            debounce_time=args.debounce
        )
