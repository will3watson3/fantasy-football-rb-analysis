import pandas as pd

def build_player_team_map(pbp_clean: pd.DataFrame) -> pd.DataFrame:
    """
    For each season + player, pick the team they played the MOST offensive snaps for,
    based on play-by-play data.

    Returns:
        DataFrame with columns: ['season', 'clean_name', 'pbp_team']
    """

    df = pbp_clean.copy()

    pieces = []

    # -----------------------------------
    # QBs: passer
    # -----------------------------------
    if "passer_player_name" in df.columns:
        mask = df["passer_player_name"].notna()
        qbs = df.loc[mask, ["season", "posteam", "passer_player_name"]].copy()
        qbs = qbs.rename(columns={"passer_player_name": "clean_name"})
        pieces.append(qbs)

    # -----------------------------------
    # RBs: rusher
    # -----------------------------------
    if "rusher_player_name" in df.columns:
        mask = df["rusher_player_name"].notna()
        rbs = df.loc[mask, ["season", "posteam", "rusher_player_name"]].copy()
        rbs = rbs.rename(columns={"rusher_player_name": "clean_name"})
        pieces.append(rbs)

    # -----------------------------------
    # WR/TE: receiver
    # -----------------------------------
    if "receiver_player_name" in df.columns:
        mask = df["receiver_player_name"].notna()
        wrs = df.loc[mask, ["season", "posteam", "receiver_player_name"]].copy()
        wrs = wrs.rename(columns={"receiver_player_name": "clean_name"})
        pieces.append(wrs)

    # Combine all rows
    player_team_plays = pd.concat(pieces, ignore_index=True)

    # Count plays per (season, player, team)
    counts = (
        player_team_plays
        .groupby(["season", "clean_name", "posteam"])
        .size()
        .reset_index(name="plays")
    )

    # Pick team with the most snaps for each player-season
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
