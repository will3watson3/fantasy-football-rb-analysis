import pandas as pd
import numpy as np

# -----------------------------
# Normalize PBP player names
# -----------------------------
def normalize_pbp_name(name):
    if pd.isna(name):
        return None
    # Example: "R.Tannehill" → "R Tannehill"
    name = name.replace(".", " ")
    name = " ".join(name.split())       # collapse whitespace
    return name.upper()                 # match Fantasy normalization


def build_player_team_map(pbp_clean: pd.DataFrame) -> pd.DataFrame:
    """
    For each season + player, assign the team they played the MOST snaps for.
    Returns dataframe with:
        ['season', 'clean_name', 'pbp_team']
    """

    df = pbp_clean.copy()

    pieces = []

    # Quarterbacks
    if "passer_player_name" in df.columns:
        mask = df["passer_player_name"].notna()
        qbs = df.loc[mask, ["season", "posteam", "passer_player_name"]].copy()
        qbs["clean_name"] = qbs["passer_player_name"].apply(normalize_pbp_name)
        pieces.append(qbs[["season", "posteam", "clean_name"]])

    # Running backs
    if "rusher_player_name" in df.columns:
        mask = df["rusher_player_name"].notna()
        rbs = df.loc[mask, ["season", "posteam", "rusher_player_name"]].copy()
        rbs["clean_name"] = rbs["rusher_player_name"].apply(normalize_pbp_name)
        pieces.append(rbs[["season", "posteam", "clean_name"]])

    # Receivers (WR/TE/RB catches)
    if "receiver_player_name" in df.columns:
        mask = df["receiver_player_name"].notna()
        wrs = df.loc[mask, ["season", "posteam", "receiver_player_name"]].copy()
        wrs["clean_name"] = wrs["receiver_player_name"].apply(normalize_pbp_name)
        pieces.append(wrs[["season", "posteam", "clean_name"]])

    # Combine all player–team events
    player_team_plays = pd.concat(pieces, ignore_index=True)

    # Count snaps per (season, player, team)
    counts = (
        player_team_plays
        .groupby(["season", "clean_name", "posteam"])
        .size()
        .reset_index(name="plays")
    )

    # Pick team with most snaps
    counts = counts.sort_values(
        ["season", "clean_name", "plays"],
        ascending=[True, True, False]
    )

    primary = counts.drop_duplicates(
        subset=["season", "clean_name"],
        keep="first"
    )

    primary = primary.rename(columns={"posteam": "pbp_team"})
    return primary[["season", "clean_name", "pbp_team"]]
