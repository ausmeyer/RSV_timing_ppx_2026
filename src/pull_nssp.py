"""Download weekly NSSP data from CDC with pagination and retries."""

import logging
import time

import pandas as pd
import requests

logger = logging.getLogger(__name__)


def fetch_nssp_page(
    dataset_id: str,
    base_url: str,
    fields: list[str],
    start_date: str,
    end_date: str,
    date_field: str,
    limit: int,
    offset: int,
    timeout: int
) -> list[dict]:
    """Fetch a single page of data from Socrata."""

    # Build query - filter to state-level data only using trend_source
    select = ",".join(fields)
    where = (
        f"{date_field} >= '{start_date}' AND {date_field} <= '{end_date}' "
        f"AND trend_source = 'State'"
    )

    url = f"{base_url}/{dataset_id}.json"
    params = {
        "$select": select,
        "$where": where,
        "$limit": limit,
        "$offset": offset,
        "$order": f"{date_field} ASC"
    }

    response = requests.get(url, params=params, timeout=timeout)
    response.raise_for_status()

    return response.json()


def fetch_nssp(
    dataset_id: str,
    base_url: str,
    fields: dict,
    start_date: str,
    end_date: str,
    timeout: int = 30,
    max_retries: int = 3,
    page_size: int = 50000
) -> pd.DataFrame:
    """
    Fetch NSSP data from Socrata with pagination and retry logic.

    Args:
        dataset_id: Socrata dataset identifier
        base_url: Base URL for Socrata API
        fields: Dictionary mapping logical names to Socrata field names
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        timeout: Request timeout in seconds
        max_retries: Maximum retry attempts per page
        page_size: Number of records per page

    Returns:
        DataFrame with extracted data
    """
    # Get list of Socrata field names to select
    socrata_fields = list(fields.values())
    date_field = fields["week_end"]

    all_records = []
    offset = 0

    logger.info(f"Fetching NSSP data from {start_date} to {end_date}")

    while True:
        # Retry logic with exponential backoff
        for attempt in range(max_retries):
            try:
                records = fetch_nssp_page(
                    dataset_id=dataset_id,
                    base_url=base_url,
                    fields=socrata_fields,
                    start_date=start_date,
                    end_date=end_date,
                    date_field=date_field,
                    limit=page_size,
                    offset=offset,
                    timeout=timeout
                )
                break
            except requests.exceptions.RequestException as e:
                wait_time = 2 ** attempt
                logger.warning(
                    f"Request failed (attempt {attempt + 1}/{max_retries}): {e}. "
                    f"Retrying in {wait_time}s..."
                )
                if attempt == max_retries - 1:
                    raise
                time.sleep(wait_time)

        if not records:
            break

        all_records.extend(records)
        logger.info(f"Fetched {len(all_records)} records so far...")

        if len(records) < page_size:
            break

        offset += page_size

    logger.info(f"Total records fetched: {len(all_records)}")

    # Convert to DataFrame
    df = pd.DataFrame(all_records)

    # Rename columns from Socrata names to logical names
    reverse_mapping = {v: k for k, v in fields.items()}
    df = df.rename(columns=reverse_mapping)

    # Convert date column
    df["week_end"] = pd.to_datetime(df["week_end"])

    # Convert numeric columns
    numeric_cols = ["rsv_pct", "rsv_pct_smoothed", "covid_pct", "flu_pct", "combined_pct"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Rename geography to jurisdiction for consistency with rest of pipeline
    if "geography" in df.columns:
        df = df.rename(columns={"geography": "jurisdiction"})

    return df
