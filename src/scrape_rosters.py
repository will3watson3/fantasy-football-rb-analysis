import pandas as pd
import requests

TEAM_LIST = [
    "ARI","ATL","BAL","BUF","CAR","CHI","CIN","CLE","DAL","DEN",
    "DET","GB","HOU","IND","JAX","KC","LAC","LAR","LV","MIA",
    "MIN","NE","NO","NYG","NYJ","PHI","PIT","SEA","SF","TB",
    "TEN","WAS"
]

def build_true_rosters(season: int) -> pd.DataFrame:
    """
    Scrapes 100% accurate player → team mappings using ESPN's NFL roster API.
    Much more reliable than Football Reference HTML.
    
    Returns:
        DataFrame: season | clean_name | true_team
    """

    all_rows = []

    for team in TEAM_LIST:
        url = f"https://site.api.espn.com/apis/v2/sports/football/nfl/teams/{team}/roster"
        print(f"[SCRAPE] {team} roster {season} ...")

        r = requests.get(url)
        if r.status_code != 200:
            print(f"[SCRAPE] Failed for {team} ({r.status_code})")
            continue

        data = r.json()

        if "athletes" not in data:
            print(f"[SCRAPE] No athletes for {team}")
            continue

        athletes = data["athletes"]

        for group in athletes:  # offense/defense/special
            for player in group.get("items", []):
                name = player.get("displayName")
                if not name:
                    continue
                    
                all_rows.append({
                    "season": season,
                    "clean_name": name.strip(),
                    "true_team": team
                })

    df = pd.DataFrame(all_rows)
    
    if df.empty:
        raise ValueError("No rosters scraped — ESPN API failed.")
    
    print(f"[SCRAPE] Built true roster map: {len(df)} players for {season}")
    return df


def build_true_rosters_from_pbp(pbp_clean, season: int):
    """
    Build player → team mappings directly from play-by-play data.
    For each player, assign the team they played the MOST snaps for.
    
    Returns:
        DataFrame: season | clean_name | true_team
    """
    
    def normalize_name(name):
        """Normalize PBP names to match FantasyPros format better"""
        if pd.isna(name):
            return None
        # Remove periods and extra spaces
        # "C.Kupp" → "C Kupp" (still won't match "Cooper Kupp" but better than nothing)
        name = name.replace(".", " ").strip()
        return " ".join(name.split())  # Remove extra spaces
    
    df = pbp_clean[pbp_clean["season"] == season].copy()
    
    all_rows = []
    
    # QBs (passers)
    if "passer_player_name" in df.columns:
        qb_plays = df[df["passer_player_name"].notna()].copy()
        qb_plays["normalized_name"] = qb_plays["passer_player_name"].apply(normalize_name)
        qb_counts = qb_plays.groupby(["normalized_name", "posteam"]).size().reset_index(name="plays")
        qb_counts = qb_counts.sort_values("plays", ascending=False).drop_duplicates("normalized_name", keep="first")
        for _, row in qb_counts.iterrows():
            all_rows.append({
                "season": season,
                "clean_name": row["normalized_name"],
                "true_team": row["posteam"]
            })
    
    # RBs (rushers)
    if "rusher_player_name" in df.columns:
        rb_plays = df[df["rusher_player_name"].notna()].copy()
        rb_plays["normalized_name"] = rb_plays["rusher_player_name"].apply(normalize_name)
        rb_counts = rb_plays.groupby(["normalized_name", "posteam"]).size().reset_index(name="plays")
        rb_counts = rb_counts.sort_values("plays", ascending=False).drop_duplicates("normalized_name", keep="first")  # FIXED
        for _, row in rb_counts.iterrows():
            all_rows.append({
                "season": season,
                "clean_name": row["normalized_name"],
                "true_team": row["posteam"]
            })
    
    # WR/TE (receivers)
    if "receiver_player_name" in df.columns:
        wr_plays = df[df["receiver_player_name"].notna()].copy()
        wr_plays["normalized_name"] = wr_plays["receiver_player_name"].apply(normalize_name)
        wr_counts = wr_plays.groupby(["normalized_name", "posteam"]).size().reset_index(name="plays")
        wr_counts = wr_counts.sort_values("plays", ascending=False).drop_duplicates("normalized_name", keep="first")  # FIXED
        for _, row in wr_counts.iterrows():
            all_rows.append({
                "season": season,
                "clean_name": row["normalized_name"],
                "true_team": row["posteam"]
            })
    
    roster_df = pd.DataFrame(all_rows)
    
    # Remove duplicates (players appearing in multiple positions)
    roster_df = roster_df.drop_duplicates(subset=["clean_name"], keep="first")
    
    print(f"[PBP] Built roster map from play-by-play: {len(roster_df)} players for {season}")
    return roster_df

from difflib import SequenceMatcher

def fuzzy_match_names(fantasy_df, pbp_roster_df, threshold=0.6):
    """
    Fuzzy match FantasyPros names to PBP names.
    
    Args:
        fantasy_df: DataFrame from fetch_fantasypros_ppr_overall()
        pbp_roster_df: DataFrame from build_true_rosters_from_pbp()
        threshold: Minimum similarity score (0-1) to consider a match
    
    Returns: 
        dictionary mapping FantasyPros clean_name -> PBP clean_name
    """
    
    def similarity(name1, name2):
        """Calculate similarity ratio between two names"""
        # Normalize: uppercase, remove periods, extra spaces
        n1 = name1.upper().replace(".", " ").strip()
        n2 = name2.upper().replace(".", " ").strip()
        
        # Check if last names match exactly (most reliable)
        last1 = n1.split()[-1] if n1.split() else ""
        last2 = n2.split()[-1] if n2.split() else ""
        
        if last1 == last2 and last1 != "":
            # Last names match - check first initial
            first1 = n1.split()[0][0] if n1.split() else ""
            first2 = n2.split()[0][0] if n2.split() else ""
            
            if first1 == first2:
                return 1.0  # Perfect match
            else:
                return 0.7  # Last name match but different first initial
        
        # Fall back to full string similarity
        return SequenceMatcher(None, n1, n2).ratio()
    
    name_mapping = {}
    pbp_names = pbp_roster_df['clean_name'].unique()
    
    for fp_name in fantasy_df['clean_name'].unique():
        best_match = None
        best_score = 0
        
        for pbp_name in pbp_names:
            score = similarity(fp_name, pbp_name)
            
            if score > best_score:
                best_score = score
                best_match = pbp_name
        
        if best_score >= threshold:
            name_mapping[fp_name] = best_match
    
    print(f"[FUZZY] Matched {len(name_mapping)}/{len(fantasy_df['clean_name'].unique())} players (threshold={threshold})")
    return name_mapping