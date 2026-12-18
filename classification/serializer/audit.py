"""Check a task's records against RelBench's first leaderboard rule: a prediction may use only database rows
dated strictly before its prediction time. Reads only the manifests, as serialize.py does.

    python audit.py <database dir> <task> [records per prediction time | all]

First, where the data holds rows that a record must not show: counts over every row of the task's tables.
Then the test: records built once from the whole database and once from the database cut to rows dated
strictly before their prediction time (undated tables whole). The two must be identical; a record that cannot be built from the cut alone
fails. How a table is shown is decided for each prediction time from the same earlier rows; the test also
compares those decisions directly, since a sampled record may not show a difference. It takes the first, middle and last prediction time of each split and a sample of their rows,
or with `all` every row of every prediction time.
"""

import copy
import sys

import polars as pl
import serialize

if __name__ == "__main__":
    root, task = sys.argv[1:3]
    count = sys.argv[3] if len(sys.argv) > 3 else "20"
    records = serialize.Records(root, task)
    meta, spec, db = records.meta, records.task, records.db
    tables = serialize.tasks(root, task).with_columns(_time=pl.col(spec["time_col"]))
    entity = meta[spec["entity_table"]]
    if entity["time_col"]:
        own = db[spec["entity_table"]].select(pl.col(entity["pkey"]).alias(spec["entity_col"]), _own=pl.col(entity["time_col"]))
        dated = tables.join(own, on=spec["entity_col"], how="left").group_by("split").agg((pl.col("_own") >= pl.col("_time")).sum()).sort("split")
        print("entity rows dated on or after the prediction time:", dict(dated.rows()))
    for table, column in records.pointing:
        child = meta[table]["time_col"]
        for key, parent in meta[table]["fkeys"].items():
            if key != column and meta[parent]["time_col"]:
                stamp = db[parent].select(pl.col(meta[parent]["pkey"]).alias(key), _parent=pl.col(meta[parent]["time_col"]))
                found = db[table].select(key, *[child] if child else []).join(stamp, on=key, how="left")
                if child:
                    print(f"{parent} rows inlined into {table} and dated after the row that points at them: {found.filter(pl.col('_parent') > pl.col(child)).height:,}")
                else:
                    print(f"undated {table} rows that inline a dated {parent} row: {found['_parent'].is_not_null().sum():,}")
    stamps = set(tables["_time"].unique().to_list())
    read = [name for name, m in meta.items() if m["time_col"] and name in spec.get("sql", "")]
    on_day = {name: int(db[name][meta[name]["time_col"]].is_in(sorted(stamps)).sum()) for name in read}
    print(f"label windows that end exactly on a prediction time: {sum(s + records.span in stamps for s in stamps)} of {len(stamps)}; rows the label SQL reads dated on one:", on_day)

    for split in ("train", "val", "test"):
        rows = tables.filter(pl.col("split") == split)
        times = sorted(rows["_time"].unique().to_list())
        chosen = times if count == "all" else sorted({times[0], times[len(times) // 2], times[-1]})
        same = total = failed = alike = 0
        for when in chosen:
            cut = copy.copy(records)
            cut.hold({name: frame.filter(pl.col(meta[name]["time_col"]) < when) if meta[name]["time_col"] else frame for name, frame in db.items()})
            alike += records.decide(when) == cut.decide(when)  # how tables are shown, whether or not a sampled record shows the difference
            picked = rows.filter(pl.col("_time") == when)[spec["entity_col"]]
            for key in (picked if count == "all" else picked.sample(min(int(count), len(picked)), seed=0)).to_list():
                total += 1
                try:
                    same += records.record(key, when) == cut.record(key, when)
                except Exception:  # it needs a row the cut does not have
                    failed += 1
        print(f"{split}: {same} of {total} records identical when built only from rows dated before their prediction time" + (f"; {failed} cannot be built from them" if failed else "")
              + f"; formats decided alike at {alike} of {len(chosen)} prediction times")
