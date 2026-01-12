import nfl_data_py as nfl
import pandas as pd
import os

def load_pbp_data(
    years=range(2020, 2024),
    cache_path="data/processed/pbp.parquet",
    use_cache=True,
    select_cols=None
):
    years = list(years)

    # ---------------------------------------------------------------------
    # 1. LOAD FROM CACHE (IF VALID)
    # ---------------------------------------------------------------------
    if use_cache and os.path.exists(cache_path):
        print(f"[INFO] Loading cached PBP data from {cache_path}")
        df = pd.read_parquet(cache_path)

        # Ensure regular season only
        if "season_type" in df.columns:
            df = df[df["season_type"] == "REG"].copy()
            print(f"[INFO] (cache) Filtered to regular season: {len(df):,} rows")

        if select_cols is not None:
            # Guarantee season_type is retained
            cols_to_keep = list(select_cols)
            if "season_type" not in cols_to_keep:
                cols_to_keep.append("season_type")

            existing_cols = [c for c in cols_to_keep if c in df.columns]
            df = df[existing_cols]

        print(f"[INFO] Loaded cache: {df.shape[0]:,} rows")
        return df

    # ---------------------------------------------------------------------
    # 2. DOWNLOAD FRESH DATA
    # ---------------------------------------------------------------------
    print(f"[INFO] Downloading play-by-play data for seasons: {years}")
    df = nfl.import_pbp_data(years)
    print(f"[INFO] Download complete: {df.shape[0]:,} rows")

    # DEBUG: print what kinds of season_type exist
    print("[DEBUG] BEFORE FILTER — season_type:")
    print(df["season_type"].value_counts(dropna=False))

    # ---------------------------------------------------------------------
    # FILTER REGULAR SEASON ONLY
    # ---------------------------------------------------------------------
    df = df[df["season_type"] == "REG"].copy()

    print("[DEBUG] AFTER FILTER — season_type:")
    print(df["season_type"].value_counts(dropna=False))
    print(f"[INFO] Filtered to regular season: {len(df):,} rows")

    # ---------------------------------------------------------------------
    # 3. OPTIONAL COLUMN FILTERING
    # ---------------------------------------------------------------------
    if select_cols is not None:
        cols_to_keep = list(select_cols)
        if "season_type" not in cols_to_keep:
            cols_to_keep.append("season_type")

        existing_cols = [c for c in cols_to_keep if c in df.columns]
        df = df[existing_cols]
        print(f"[INFO] Filtered to selected columns: {len(existing_cols)} cols")

    # ---------------------------------------------------------------------
    # 4. OPTIMIZE & SAVE
    # ---------------------------------------------------------------------
    df = df.convert_dtypes()
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    df.to_parquet(cache_path, index=False)
    print(f"[INFO] Saved PBP data to {cache_path}")

    return df

