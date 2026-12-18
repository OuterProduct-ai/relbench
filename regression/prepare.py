"""Prepare driver-position prompts using the pinned RelBench 3.1 data."""

import argparse
from pathlib import Path

import duckdb
import pandas as pd
from huggingface_hub import snapshot_download
from relbench.load import RelBenchDataset

REVISION = "21d7284df2a9621c71f21bc4a1a30b7e8effb8dd"


def driver_form(db):
    return db.sql("""
        WITH races AS (
            SELECT *, count(*) OVER (PARTITION BY raceId, date) AS field_size FROM results
        ), recent AS (
            SELECT k.idx, k.cutoff, r.*,
                   row_number() OVER (PARTITION BY k.idx ORDER BY date DESC, raceId DESC, resultId DESC) AS start_no
            FROM seeds k JOIN races r ON r.driverId = k.entity AND r.date < k.cutoff
        ), driver AS (
            SELECT idx, cutoff, first(constructorId ORDER BY start_no) AS team,
                count(*) starts, date_diff('day', max(date), cutoff) days_ago,
                avg(field_size) FILTER (start_no <= 6) field_last6,
                avg(positionOrder) FILTER (start_no <= 6) finish6,
                avg(grid) FILTER (start_no <= 6) grid6,
                avg(positionOrder) FILTER (start_no <= 12) finish12,
                avg(grid) FILTER (start_no <= 12) grid12,
                avg((position IS NULL)::INT) FILTER (start_no <= 12) retired12,
                string_agg(concat(grid, '/', positionOrder), ' ' ORDER BY start_no)
                    FILTER (start_no <= 6) AS grid_finish_newest_first
            FROM recent GROUP BY idx, cutoff
        ), team_results AS (
            SELECT d.idx, r.grid, r.positionOrder,
                   row_number() OVER (PARTITION BY d.idx ORDER BY r.date DESC, r.resultId DESC) AS n
            FROM driver d JOIN results r ON d.team = r.constructorId AND r.date < d.cutoff
        ), teams AS (
            SELECT idx, avg(positionOrder) team_finish12, avg(grid) team_grid12
            FROM team_results WHERE n <= 12 GROUP BY idx
        )
        SELECT k.idx, year(k.cutoff) AS season, d.* EXCLUDE (idx, cutoff, team),
               t.* EXCLUDE (idx), coalesce((finish6 + grid6 + team_finish12) / 3, 13) AS estimate
        FROM seeds k LEFT JOIN driver d USING (idx) LEFT JOIN teams t USING (idx)
    """).df()


def prepare(out: Path):
    local = snapshot_download(
        "stanford-star/relbench-v1",
        repo_type="dataset",
        revision=REVISION,
        allow_patterns=[
            "rel-f1/manifest.yaml",
            "rel-f1/tasks/driver-position/*",
            "rel-f1/db/results.parquet",
        ],
    )
    root = Path(local) / "rel-f1"
    spec = RelBenchDataset(root).load_task("driver-position")
    parts = []
    for split in ("train", "val", "test"):
        frame = spec.get_table(split, mask_input_cols=split == "test").df
        parts.append(frame.assign(split=split))
    rows = pd.concat(parts, ignore_index=True).rename(
        columns={"driverId": "entity", "date": "cutoff", "position": "target"}
    )
    if rows.duplicated(["entity", "cutoff"]).any() or rows.loc[rows.split == "test", "target"].notna().any():
        raise ValueError("Expected unique driver/date pairs and masked test labels")
    rows["end"] = rows.cutoff + pd.Timedelta(days=60)
    with duckdb.connect() as db:
        db.from_parquet(str(root / "db/results.parquet")).create_view("results")
        db.register("seeds", rows[["entity", "cutoff"]].reset_index(names="idx"))
        features = driver_form(db).set_index("idx").loc[rows.index]
    rows["offset"] = features.estimate
    rows["value"] = rows.target - rows.offset
    rows["prompt"] = [
        " ".join(
            f"{key}={v:.5g}" if isinstance(v, float) else f"{key}={v}"
            for key, v in zip(features.columns, values, strict=True)
            if pd.notna(v)
        )
        for values in features.itertuples(index=False, name=None)
    ]
    out.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(out / "input.parquet", compression="zstd", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    prepare(parser.parse_args().raw / "rel-f1__driver-position")
