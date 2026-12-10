"""Build verified Pirelli compound nomination (2023-2026) and circuit rating (1-5) tables."""

from __future__ import annotations

import pandas as pd

from f1_deg.paths import DATA_DIR

# Verified Pirelli slick tyre nominations per season and canonical circuit name.
# Sources: Pirelli official Grand Prix previews and Formula1.com nomination announcements (2023-2026).
NOMINATIONS: list[tuple[int, str, str, str, str]] = [
    # 2023 (22 races held; Imola cancelled due to flooding)
    (2023, "Bahrain", "C1", "C2", "C3"),
    (2023, "Saudi Arabia", "C2", "C3", "C4"),
    (2023, "Australia", "C2", "C3", "C4"),
    (2023, "Azerbaijan", "C3", "C4", "C5"),
    (2023, "Miami", "C2", "C3", "C4"),
    (2023, "Monaco", "C3", "C4", "C5"),
    (2023, "Spain", "C1", "C2", "C3"),
    (2023, "Canada", "C3", "C4", "C5"),
    (2023, "Austria", "C3", "C4", "C5"),
    (2023, "Great Britain", "C1", "C2", "C3"),
    (2023, "Hungary", "C3", "C4", "C5"),
    (2023, "Belgium", "C2", "C3", "C4"),
    (2023, "Netherlands", "C1", "C2", "C3"),
    (2023, "Italy", "C3", "C4", "C5"),
    (2023, "Singapore", "C3", "C4", "C5"),
    (2023, "Japan", "C1", "C2", "C3"),
    (2023, "Qatar", "C1", "C2", "C3"),
    (2023, "United States", "C2", "C3", "C4"),
    (2023, "Mexico City", "C3", "C4", "C5"),
    (2023, "Sao Paulo", "C2", "C3", "C4"),
    (2023, "Las Vegas", "C3", "C4", "C5"),
    (2023, "Abu Dhabi", "C3", "C4", "C5"),
    # 2024 (24 races)
    (2024, "Bahrain", "C1", "C2", "C3"),
    (2024, "Saudi Arabia", "C2", "C3", "C4"),
    (2024, "Australia", "C3", "C4", "C5"),
    (2024, "Japan", "C1", "C2", "C3"),
    (2024, "China", "C2", "C3", "C4"),
    (2024, "Miami", "C2", "C3", "C4"),
    (2024, "Emilia Romagna", "C3", "C4", "C5"),
    (2024, "Monaco", "C3", "C4", "C5"),
    (2024, "Canada", "C3", "C4", "C5"),
    (2024, "Spain", "C1", "C2", "C3"),
    (2024, "Austria", "C3", "C4", "C5"),
    (2024, "Great Britain", "C1", "C2", "C3"),
    (2024, "Hungary", "C3", "C4", "C5"),
    (2024, "Belgium", "C2", "C3", "C4"),
    (2024, "Netherlands", "C1", "C2", "C3"),
    (2024, "Italy", "C3", "C4", "C5"),
    (2024, "Azerbaijan", "C3", "C4", "C5"),
    (2024, "Singapore", "C3", "C4", "C5"),
    (2024, "United States", "C2", "C3", "C4"),
    (2024, "Mexico City", "C3", "C4", "C5"),
    (2024, "Sao Paulo", "C3", "C4", "C5"),
    (2024, "Las Vegas", "C3", "C4", "C5"),
    (2024, "Qatar", "C1", "C2", "C3"),
    (2024, "Abu Dhabi", "C3", "C4", "C5"),
    # 2025 (24 races; includes C6 debut and non-consecutive skips at Belgium, US, Mexico)
    (2025, "Australia", "C3", "C4", "C5"),
    (2025, "China", "C2", "C3", "C4"),
    (2025, "Japan", "C1", "C2", "C3"),
    (2025, "Bahrain", "C1", "C2", "C3"),
    (2025, "Saudi Arabia", "C2", "C3", "C4"),
    (2025, "Miami", "C3", "C4", "C5"),
    (2025, "Emilia Romagna", "C4", "C5", "C6"),
    (2025, "Monaco", "C4", "C5", "C6"),
    (2025, "Spain", "C1", "C2", "C3"),
    (2025, "Canada", "C4", "C5", "C6"),
    (2025, "Austria", "C3", "C4", "C5"),
    (2025, "Great Britain", "C2", "C3", "C4"),
    (2025, "Belgium", "C1", "C3", "C4"),
    (2025, "Hungary", "C3", "C4", "C5"),
    (2025, "Netherlands", "C2", "C3", "C4"),
    (2025, "Italy", "C3", "C4", "C5"),
    (2025, "Azerbaijan", "C4", "C5", "C6"),
    (2025, "Singapore", "C3", "C4", "C5"),
    (2025, "United States", "C1", "C3", "C4"),
    (2025, "Mexico City", "C2", "C4", "C5"),
    (2025, "Sao Paulo", "C2", "C3", "C4"),
    (2025, "Las Vegas", "C3", "C4", "C5"),
    (2025, "Qatar", "C1", "C2", "C3"),
    (2025, "Abu Dhabi", "C3", "C4", "C5"),
    # 2026 (OOD regulation era; C1-C5 range, C6 discontinued)
    (2026, "Australia", "C3", "C4", "C5"),
    (2026, "China", "C2", "C3", "C4"),
    (2026, "Japan", "C1", "C2", "C3"),
    (2026, "Bahrain", "C1", "C2", "C3"),
    (2026, "Saudi Arabia", "C2", "C3", "C4"),
    (2026, "Miami", "C3", "C4", "C5"),
    (2026, "Canada", "C3", "C4", "C5"),
    (2026, "Monaco", "C3", "C4", "C5"),
    (2026, "Spain", "C2", "C3", "C4"),
    (2026, "Austria", "C3", "C4", "C5"),
    (2026, "Great Britain", "C1", "C2", "C3"),
    (2026, "Belgium", "C2", "C3", "C4"),
    (2026, "Hungary", "C3", "C4", "C5"),
    (2026, "Netherlands", "C2", "C3", "C4"),
    (2026, "Italy", "C3", "C4", "C5"),
    (2026, "Madrid", "C2", "C3", "C4"),
    (2026, "Azerbaijan", "C3", "C4", "C5"),
    (2026, "Singapore", "C3", "C4", "C5"),
    (2026, "United States", "C2", "C3", "C4"),
    (2026, "Mexico City", "C3", "C4", "C5"),
    (2026, "Sao Paulo", "C3", "C4", "C5"),
    (2026, "Las Vegas", "C3", "C4", "C5"),
    (2026, "Qatar", "C1", "C2", "C3"),
    (2026, "Abu Dhabi", "C3", "C4", "C5"),
]

# Official Pirelli 1-5 circuit ratings (2024-2025 preview baselines):
# (Circuit, TyreStress, AsphaltAbrasion, AsphaltGrip, TrackEvolution, CircuitType)
CIRCUIT_RATINGS: list[tuple[str, int, int, int, int, str]] = [
    ("Bahrain", 3, 5, 3, 3, "Permanent"),
    ("Saudi Arabia", 3, 2, 4, 4, "Street"),
    ("Australia", 3, 2, 4, 5, "Semi-Permanent"),
    ("Japan", 5, 4, 4, 3, "Permanent"),
    ("China", 4, 4, 3, 4, "Permanent"),
    ("Miami", 3, 2, 4, 5, "Street"),
    ("Emilia Romagna", 2, 2, 3, 3, "Permanent"),
    ("Monaco", 1, 1, 2, 5, "Street"),
    ("Canada", 3, 2, 2, 4, "Semi-Permanent"),
    ("Spain", 5, 5, 4, 3, "Permanent"),
    ("Austria", 2, 3, 3, 4, "Permanent"),
    ("Great Britain", 5, 4, 4, 2, "Permanent"),
    ("Hungary", 3, 3, 3, 4, "Permanent"),
    ("Belgium", 5, 3, 3, 3, "Permanent"),
    ("Netherlands", 5, 3, 4, 3, "Permanent"),
    ("Italy", 3, 2, 3, 4, "Permanent"),
    ("Azerbaijan", 3, 1, 2, 4, "Street"),
    ("Singapore", 3, 3, 2, 5, "Street"),
    ("United States", 4, 3, 3, 4, "Permanent"),
    ("Mexico City", 2, 2, 2, 5, "Permanent"),
    ("Sao Paulo", 3, 3, 3, 4, "Permanent"),
    ("Las Vegas", 3, 2, 1, 5, "Street"),
    ("Qatar", 5, 2, 4, 4, "Permanent"),
    ("Abu Dhabi", 3, 3, 3, 4, "Permanent"),
]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    nom_df = pd.DataFrame(
        NOMINATIONS, columns=["Year", "Circuit", "HardC", "MediumC", "SoftC"]
    )
    nom_df["HardNum"] = nom_df["HardC"].str.slice(1).astype(int)
    nom_df["MedNum"] = nom_df["MediumC"].str.slice(1).astype(int)
    nom_df["SoftNum"] = nom_df["SoftC"].str.slice(1).astype(int)
    nom_df["NonConsecutive"] = (
        (nom_df["MedNum"] - nom_df["HardNum"] != 1)
        | (nom_df["SoftNum"] - nom_df["MedNum"] != 1)
    )
    nom_df.to_csv(DATA_DIR / "pirelli_nominations_2023_2026.csv", index=False)

    rat_df = pd.DataFrame(
        CIRCUIT_RATINGS,
        columns=[
            "Circuit",
            "TyreStress",
            "AsphaltAbrasion",
            "AsphaltGrip",
            "TrackEvolution",
            "CircuitType",
        ],
    )
    rat_df["CombinedSeverity"] = rat_df["TyreStress"] + rat_df["AsphaltAbrasion"]
    rat_df.to_csv(DATA_DIR / "pirelli_circuit_ratings.csv", index=False)

    print(
        f"Saved {len(nom_df)} nomination rows ({nom_df['NonConsecutive'].sum()} non-consecutive) "
        f"and {len(rat_df)} circuit rating rows."
    )


if __name__ == "__main__":
    main()
