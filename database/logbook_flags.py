import pandas as pd

# Read logbook
xlsx_url = "https://docs.google.com/spreadsheets/d/11HGFfdIwgw48tLejh3nTuS204q5MC6n18jJW-pSLFfU/export?format=xlsx&gid=1885804395"
logbook = pd.read_excel(xlsx_url, dtype=str)

logbook["start_time"] = (
    pd.to_datetime(logbook["Start date"] + " " + logbook["Start time"], format="mixed")
    .dt.tz_localize("Europe/Copenhagen")
    .dt.tz_convert("UTC")
)

logbook["end_time"] = (
    pd.to_datetime(
        logbook["End date"] + " " + logbook["End time"],
        format="mixed",
    )
    .dt.tz_localize("Europe/Copenhagen")
    .dt.tz_convert("UTC")
)

# Only parse logbook entries that have a start date after 2025-04-01
# N.B.: Missing timestamps are silently dropped
logbook = logbook[logbook["start_time"] >= pd.Timestamp("2025-04-01 00:00+00:00")]

# Initialize logbook flags DataFrame with 1-minute intervals
start_time = logbook["start_time"].min()
end_time = logbook["end_time"].max()
times = pd.date_range(start_time, end_time, freq="1min")
logbook_flags = pd.DataFrame(index=times)

# Create cleaning flag
cleaning_events = logbook[logbook["Event type"] == "Cleaning / regular inspection"]

logbook_flags["cleaning_flag"] = False
for _, row in cleaning_events.iterrows():
    logbook_flags.loc[ row["start_time"]: row["end_time"], "cleaning_flag"] = True

# Create soiling flags
cleaning_days_threshold = 3
remove_soiling_levels = ["3", "4"]

for component in ["ghi", "dhi", "dni"]:
    # Soiling level column name in the logbook
    soiling_column = f"Soiling level (before cleaning) [{component.upper()}]"

    # Create subset of logbook entries only containing events with soiling
    soiling_events = logbook[logbook[soiling_column].isin(remove_soiling_levels)]

    # Initialize soiling flag column
    logbook_flags[f"soiling_flag_{component}"] = False
    for _, row in soiling_events.iterrows():
        soiling_timestamp = row["start_time"]

        # Identify if there was a cleaning event N days ago (see cleaning_days_threshold)
        prev_cleaning_times = logbook_flags.index[
            (
                logbook_flags.index
                >= soiling_timestamp - pd.Timedelta(days=cleaning_days_threshold)
            )
            & (logbook_flags.index < soiling_timestamp)
            & logbook_flags["cleaning_flag"]
        ]

        if not prev_cleaning_times.empty:
            # if there was a cleaning event, flag up to the event
            period_start = prev_cleaning_times.max()
        else:
            # if there was no cleaning event in the past N days, flag the past N days
            period_start = soiling_timestamp - pd.Timedelta(days=cleaning_days_threshold)

        logbook_flags.loc[period_start: soiling_timestamp, f"soiling_flag_{component}"] = True
