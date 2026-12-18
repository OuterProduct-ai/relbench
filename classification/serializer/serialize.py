"""Any RelBench entity-classification row as text, from the database and task manifests alone.

Nothing here names a table or a column of a particular database. What a record shows:
- the entity's own row;
- the rows of every table that points at the entity, each with the rows it points at inlined; many rows are
  summarized (count, dates, numbers, frequent values) and the latest are listed;
- for each link table (two or more keys and at most one other column) that points at the entity, the latest
  answer to the task's question for the other entities linked to it.
RULES chooses what else a record shows, and how it says it:
- question: the record opens with the task's question, so the rows are read knowing what is asked;
- once: a value that every row of a section shares is written once, and so is one that its listed rows share;
- ages: each listed row gives its age in days;
- windows: beside the mean of one of the table's own numbers over all rows, its mean over each recent span of
  task windows the section counts rows in;
- focus: the task's SQL names the tables its label is read from, and detail is kept for those: any other table
  gets no recent means, and one that points at the entity with more than LISTED rows lists only the latest NEAR
  after its summary;
- grandchildren: the rows that point at the entity's rows, other than at the entity itself;
- past: the entity's own answers to the task's question at each of the PAST windows before the prediction time.
Every answer comes from the database, not from the label tables: the task's own SQL asked of each of the PAST
windows before the prediction time, of the rows dated before it alone. Every row of a dated table that a record
shows or counts is dated strictly before the prediction time, as RelBench's leaderboard requires; undated tables
are shown whole. How a table is shown (which columns, which are long text, codes or digests) is decided for each
prediction time from those same rows. Key columns are left out (an identifier says nothing and invites lookup),
and so are number columns that only code a text column of the same table.
"""

import itertools
import re
import statistics
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import yaml

LISTED, TEXT, CELL, LINKS, TOP = 8, 4000, 120, 4, 4  # rows listed per table, characters of a text value (entity, listed row), linked entities shown one by one, frequent values
NEAR, PAST = 3, 20  # rows listed of a table "focus" keeps no detail for; earlier windows the task's question is asked of
RULES = set()
NONE = np.array([], dtype=np.int64)


def wordy(column):
    return not (column.dtype.is_numeric() or column.dtype.is_temporal() or column.dtype == pl.Boolean)


def numeric(column):
    return column.dtype.is_numeric() or column.dtype == pl.Boolean  # a yes/no column is summarized by its mean


def distinct(column):
    return column.drop_nulls().n_unique()


def shown(frame, keys, time):
    """The columns a record shows of a table: not keys, not the time, and not a number that codes a text column
    (each number goes with one text, and there are about as many numbers as texts)."""
    columns = [c for c in frame.columns if c not in keys and c != time]
    words = [c for c in columns if wordy(frame[c])]
    sample = frame.head(200_000)
    codes = lambda c, w: sample.select(c, w).unique().height <= 1.02 * distinct(sample[c]) <= 1.25 * 1.02 * distinct(sample[w])  # noqa: E731
    coded = {c for c in columns if c not in words and frame[c].dtype.is_integer() and distinct(sample[c]) > 1 and any(codes(c, w) for w in words)}
    return [c for c in columns if c not in coded]


def hashed(column):
    """A column of hexadecimal digests (anonymized values): only how many rows share a value says anything."""
    sample = column.drop_nulls().cast(pl.String).head(1000)
    return len(sample) > 0 and sample.str.contains(r"^[0-9a-f]{16,}$").mean() > 0.9


def lookup(column):
    """Each value of `column`, to the positions of its rows in table order."""
    found = pl.DataFrame({"key": column, "at": np.arange(len(column))}).drop_nulls("key").sort("key", maintain_order=True)
    keys, order = found["key"].to_numpy(), found["at"].to_numpy()
    if not len(keys):
        return {}
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    return {k: order[a:b] for k, a, b in zip(keys[starts].tolist(), starts.tolist(), np.r_[starts[1:], len(keys)].tolist(), strict=True)}


def words(column):
    """Values as text to count; a date column without its time when every time in it is midnight."""
    if column.dtype.is_temporal():
        return column.dt.strftime("%Y-%m-%d" if (column.dt.truncate("1d") == column).all() else "%Y-%m-%d %H:%M:%S")
    return column.cast(pl.String)


def counts(column):
    """Each value with how many rows hold it, most first; ties in order of first appearance."""
    return column.to_frame("v").group_by("v", maintain_order=True).len().sort("len", descending=True, maintain_order=True).rows()


def value(v, most):
    if isinstance(v, date):
        return f"{v:%Y-%m-%d}"
    if isinstance(v, float):
        return f"{v:,.0f}" if v.is_integer() else f"{v:.4g}"
    text = " ".join(str(v).split())
    return text if len(text) <= most else text[:most].rsplit(" ", 1)[0] + " […]"


def tasks(root, task):
    """The task's three tables one after another, with each row's split."""
    return pl.concat([pl.read_parquet(Path(root) / "tasks" / task / f"{s}.parquet").with_columns(split=pl.lit(s)) for s in ("train", "val", "test")])


class Records:
    def __init__(self, root, task):
        root = Path(root)
        self.meta = yaml.safe_load((root / "manifest.yaml").read_text())["tables"]
        self.task = yaml.safe_load((root / "tasks" / task / "manifest.yaml").read_text())
        self.span = timedelta(days=int(self.task["timedelta"].split()[0]))  # RelBench writes "<n> days"
        self.pointing = [(name, column) for name, m in self.meta.items() for column, parent in m["fkeys"].items() if parent == self.task["entity_table"]]
        self.read = [name for name in self.meta if re.search(rf"\b{re.escape(name)}\b", self.task["sql"])]  # the tables the task's SQL reads its label from
        self.hold({name: pl.read_parquet(root / "db" / f"{name}.parquet").rechunk() for name in self.meta})

    def hold(self, db):
        """Use the tables `db`, looked up once: each foreign key's rows by key, each table a key points at by its key;
        how tables are shown is decided again for each time."""
        self.db, self.decided, self.shared, self.answered, self.latest_past, self.sql = db, {}, {}, {}, {}, None
        self.index = {(name, column): lookup(db[name][column]) for name, m in self.meta.items() for column in m["fkeys"]}
        pointed = {parent for m in self.meta.values() for parent in m["fkeys"].values()} | {self.task["entity_table"]}
        self.position = {name: dict(zip(db[name][self.meta[name]["pkey"]].to_list(), range(db[name].height), strict=True)) for name in pointed}
        linking = [(name, column) for name, column in self.pointing if len(self.meta[name]["fkeys"]) >= 2]  # a link table has two or more keys
        self.keys = {(name, column): db[name][column].to_numpy() for name, column in linking}
        self.times = {name: db[name][self.meta[name]["time_col"]].to_numpy() for name, _ in linking if self.meta[name]["time_col"]}

    def decide(self, when):
        """How each table is shown at `when`, decided from its rows dated before `when` (undated tables whole)."""
        if when in self.decided:
            return self.decided[when]
        db = {name: frame.filter(pl.col(self.meta[name]["time_col"]) < when) if self.meta[name]["time_col"] else frame for name, frame in self.db.items()}
        keys = {name: {m["pkey"], *m["fkeys"]} - {None} for name, m in self.meta.items()}
        columns = {name: shown(db[name], keys[name], m["time_col"]) for name, m in self.meta.items()}
        columns[self.task["entity_table"]] = [c for c in columns[self.task["entity_table"]] if c != self.task["target_col"]]
        text = {name: {c for c in cols if wordy(db[name][c]) and (db[name][c].drop_nulls().head(2000).cast(pl.String).str.len_chars().mean() or 0) > 60} for name, cols in columns.items()}
        links = {name for name, m in self.meta.items() if len(m["fkeys"]) >= 2 and len(columns[name]) <= 1}
        # Integers with many values are codes, not quantities; digests are shown as how many rows share them.
        codes = {name: {c for c in cols if db[name][c].dtype.is_integer() and distinct(db[name][c]) > 1000} for name, cols in columns.items()}
        shared = set()
        for name, cols in columns.items():
            for c in [c for c in cols if wordy(db[name][c]) and hashed(db[name][c])]:
                if self.meta[name]["time_col"]:  # a count over every row of a dated table would include later rows
                    cols.remove(c)
                else:
                    shared.add((name, c))
                    if (name, c) not in self.shared:
                        self.shared[name, c] = dict(db[name][c].value_counts().rows())
        self.decided[when] = dict(columns=columns, text=text, links=links, codes=codes, digests=shared)
        return self.decided[when]

    def at(self, table, keys):
        """The positions in `table` of the rows that `keys` point at; null for a key without a row."""
        position = self.position[table]
        return pl.Series([position.get(k) for k in keys.to_list()], dtype=pl.Int64)

    def evidence(self, key, when):
        name = self.task["entity_table"]
        time = self.meta[name]["time_col"]
        at = self.position[name].get(key)
        own = None if at is None else self.db[name].row(at, named=True)
        lines = [f"Prediction time: {when:%Y-%m-%d}. Rows dated before it are shown; 'd' is days before it.", "", f"## {name}: the entity"]
        if own is None or time and (own[time] is None or own[time] >= when):
            lines[-1] += ": no row dated before the prediction time"
        else:
            lines += [f"{c}: {self.show(name, c, own[c], TEXT if c in self.text[name] else CELL)}" for c in self.columns[name] if own[c] is not None and str(own[c]).strip()]
        for table, column in self.pointing:
            lines += ["", *self.table(table, column, key, when)]
        if "grandchildren" in RULES:
            for table, column in self.pointing:
                lines += self.below(table, column, key, when)
        if "past" in RULES:
            lines += self.asked(key, when)
        for table, column in self.pointing:
            found = self.neighbours(table, column, key, when) if table in self.links else []
            lines += ["", *found] if found else []
        return "\n".join(lines)

    def show(self, table, c, v, most):
        if (table, c) in self.digests:
            return f"shared by {self.shared[table, c].get(v, 0):,} {table} rows"
        return value(v, most)

    def cells(self, row, owner, most):
        return " | ".join(f"{c}: {self.show(t, x, row[c], most)}" for c, (t, x) in owner.items() if row[c] is not None and str(row[c]).strip())

    def dated(self, table, rows, when):
        """`rows` of `table` dated before `when`, newest first (table order on a tie); undated rows as they are."""
        time = self.meta[table]["time_col"]
        return rows.filter(pl.col(time) < when).sort(time, descending=True, maintain_order=True) if time else rows

    def rows(self, table, column, key, when):
        return self.dated(table, self.db[table][self.index[table, column].get(key, NONE)], when), self.meta[table]["time_col"]

    def others(self, table, rows, key):
        """`rows` of `table` but those that point at the entity: it shows its own rows already."""
        for c, parent in self.meta[table]["fkeys"].items():
            if parent == self.task["entity_table"]:
                rows = rows.filter(pl.col(c).ne_missing(key))
        return rows

    def early(self, table, at, when):
        """Which of the rows of `table` at `at` are dated before `when`."""
        time = self.meta[table]["time_col"]
        return (self.db[table][time].gather(at) < when).fill_null(False) if time else None

    def inline(self, rows, owner, keys, parent, when):
        """`rows` with the columns of the `parent` rows that `keys` point at, null where that row is not dated before
        `when`."""
        at = self.at(parent, keys)
        keep = self.early(parent, at, when)
        taken, names = set(owner) | set(rows.columns), {}  # a name already taken gets its table's
        for x in self.columns[parent]:
            name = f"{parent}.{x}" if x in taken else x
            while name in taken:
                name += "'"
            names[x] = name
            taken.add(name)
        if names:
            inlined = self.db[parent].select(pl.col(list(names)).gather(at)).rename(names)
            if keep is not None:  # a dated row is inlined only if dated before the prediction time
                inlined = inlined.select(pl.when(keep).then(pl.all()))
            rows = rows.hstack(inlined)
        owner |= {shown: (parent, x) for x, shown in names.items()}
        return rows, owner

    def table(self, table, column, key, when):
        rows, _ = self.rows(table, column, key, when)
        apart = "focus" in RULES and rows.height > LISTED and table not in self.read
        return self.section(table, rows, column, f"## {table}", when, *((NEAR,) if apart else ()))

    def section(self, table, rows, skip, title, when, listed=LISTED):
        """Rows of `table`, newest first, with what each points at (but through `skip`) inlined: summarized when there
        are more than `listed`, then the latest listed."""
        time = self.meta[table]["time_col"]
        owner = {c: (table, c) for c in self.columns[table]}  # each shown column, and the table and column it comes from
        plain = "focus" in RULES and table not in self.read  # not a table the label is read from
        via = []
        for c, parent in self.meta[table]["fkeys"].items():
            if c != skip:
                rows, owner = self.inline(rows, owner, rows[c], parent, when)
                via.append(parent)
        via = f" (with {', '.join(via)})" if via else ""
        if rows.is_empty():
            return [f"{title}{via}: none"]
        lines, recent = [f"{title}{via}: {rows.height:,} row{'s' if rows.height > 1 else ''}"], []
        if time:
            dated = rows[time]
            ago = (np.datetime64(when, "ns") - dated.to_numpy()) // np.timedelta64(1, "D")
            if len(np.unique(ago)) == 1:
                lines[0] += f", all dated {dated[0]:%Y-%m-%d} ({ago[0]:,} d)"
            else:
                lines[0] += f", {ago.min():,} to {ago.max():,} d"
                spans = [self.span * k for k in (1, 4, 13, 52) if self.span * k <= when - dated.min() + self.span]
                lines.append("rows in the last " + ", ".join(f"{s.days:,} d: {int((ago <= s.days).sum()):,}" for s in spans))
                if "windows" in RULES and not plain:  # the spans that hold some of the rows, not all
                    recent = [(s.days, pl.Series(ago <= s.days)) for s in spans if 0 < (ago <= s.days).sum() < rows.height]
                days = sorted(set(ago.tolist()))
                gaps = [b - a for a, b in zip(days, days[1:], strict=False)]
                lines.append(f"days between dates with rows, latest first: {', '.join(map(str, gaps[:12]))}" + (f"; median of all {len(gaps)}: {float(statistics.median(gaps)):g}" if len(gaps) > 12 else ""))
        said = lambda some: {c: x for c, x in owner.items() if some[c][0] is not None and str(some[c][0]).strip() and some[c].n_unique() == 1}  # noqa: E731
        if "once" in RULES and rows.height > 1 and (shared := said(rows)):  # a value every row shares, once
            lines.append(f"in every row: {self.cells(rows.row(0, named=True), shared, CELL)}")
            owner = {c: x for c, x in owner.items() if c not in shared}
        if rows.height > listed:  # summarize, then list the latest
            for c in owner:
                kept = rows[c].drop_nulls()
                source, original = owner[c]
                if kept.is_empty() or original in self.text[source]:
                    continue
                if numeric(kept) and original not in self.codes[source]:
                    lines.append(f"{c}: mean {value(float(kept.mean()), CELL)}, min {value(float(kept.min()), CELL)}, max {value(float(kept.max()), CELL)}")
                    means = [(days, rows[c].filter(mask).mean()) for days, mask in recent if source == table]  # the table's own numbers
                    if any(m is not None for _, m in means):
                        lines[-1] += "; mean in the last " + ", ".join(f"{days:,} d: {value(float(m), CELL)}" for days, m in means if m is not None)
                else:
                    top = counts(words(kept))
                    repeated = [(v, n) for v, n in top if n > 1] if owner[c] not in self.digests else []  # values that occur once say nothing in a summary
                    lines.append(f"{c}: {len(top):,} distinct" + ("; " + ", ".join(f"{value(v, 40)} ({n:,})" for v, n in repeated[:TOP]) if repeated else ""))
            lines.append(f"latest {listed}:")
        top, found = rows.head(listed), []
        if "once" in RULES and 1 < top.height < rows.height and (shared := said(top)):  # and one the listed rows share
            lines.append(f"in each row below: {self.cells(top.row(0, named=True), shared, CELL)}")
            owner = {c: x for c, x in owner.items() if c not in shared}
        for row in top.iter_rows(named=True):
            stamp = ""
            if time and lines[0].find("all dated") < 0:
                stamp = f"{row[time]:%Y-%m-%d}" + (f" ({(when - row[time]).days:,} d)" if "ages" in RULES else "") + ": "
            cells = self.cells(row, owner, TEXT if rows.height == 1 else CELL)  # a lone row extends the entity
            found.append(f"- {stamp}{cells}" if cells or "once" not in RULES else f"- {stamp}".rstrip(": "))
        for line, group in itertools.groupby(found):  # identical rows once, with how many
            n = len(list(group))
            lines.append(line + (f" (×{n})" if n > 1 else ""))
        return lines

    def below(self, table, column, key, when):
        """Grandchildren: for each table that points at `table`, its rows that point at the entity's rows of `table`
        dated before `when`, but not at the entity itself."""
        pkey, lines = self.meta[table]["pkey"], []
        ids = self.rows(table, column, key, when)[0][pkey].to_list() if pkey else []
        for name, m in self.meta.items():
            for c in [c for c, parent in m["fkeys"].items() if parent == table and ids]:
                at = np.sort(np.concatenate([self.index[name, c].get(k, NONE) for k in ids]))  # table order
                found = self.others(name, self.dated(name, self.db[name][at], when), key)
                if found.height:
                    lines += ["", *self.section(name, found, c, f"## {name} pointing at its {table}", when)]
        return lines

    def neighbours(self, table, column, key, when):
        """The latest answers before `when` of other entities that share a linked row with this one."""
        other, parent = next((c, p) for c, p in self.meta[table]["fkeys"].items() if c != column)
        links, time = self.rows(table, column, key, when)
        found = links[other].drop_nulls().unique(maintain_order=True)  # a link row can lack its other key
        at = self.at(parent, found)
        early = self.early(parent, at, when)
        if early is not None:  # a dated row counts only if dated before the prediction time
            found, at = found.filter(early), at.filter(early)
        if found.is_empty():
            return []
        name = self.columns[parent][0] if self.columns[parent] else None
        lines = [f"## labels known before the prediction time of other {self.task['entity_table']} sharing a {parent} row"]
        groups = list(zip(self.db[parent][name].gather(at).to_list() if name else found.to_list(), ([p] for p in found.to_list()), strict=True))
        if len(groups) > LINKS:
            groups = [(f"any of its {len(groups):,} {parent} rows", found.to_list())]
        latest_map = self.latest_past_map(when)
        for label, ids in groups:
            linked = np.concatenate([self.index[table, other].get(p, NONE) for p in ids])
            if time:  # other entities are found only through link rows dated before the prediction time
                linked = linked[self.times[table][linked] < np.datetime64(when)]
            uniq = np.unique(self.keys[table, column][linked]).tolist() if len(linked) else []
            seen = [latest_map[mate] for mate in uniq if mate != key and mate in latest_map]
            label = "(empty)" if label is None else value(label, 60)
            lines.append(f"- {label}: {len(seen):,} labelled, {np.mean(seen):.0%} positive" if seen else f"- {label}: none labelled")
        return lines

    def latest_past_map(self, when):
        """Each entity's latest answer before `when`, cached."""
        if when not in self.latest_past:
            rows, back, label = self.answers(when)
            self.latest_past[when] = {
                ent: int(label[at[int(np.argmin(back[at]))]])
                for ent, at in rows.items()
                if len(at)
            }
        return self.latest_past[when]

    def answers(self, when):
        """The task's SQL asked at each of the PAST windows before `when`, of the rows dated before `when` alone: every
        entity's rows of the answer (by entity), how many windows back each is, and its label."""
        if when not in self.answered:
            if self.sql is None:  # DuckDB over the tables the SQL reads, handed to it once
                import duckdb

                self.sql = duckdb.connect()
                for name in self.read:
                    self.sql.register(f"{name} whole", self.db[name].to_arrow())
            for name in self.read:
                time = self.meta[name]["time_col"]
                self.sql.execute(f'CREATE OR REPLACE TEMP VIEW "{name}" AS SELECT * FROM "{name} whole"' + (f""" WHERE "{time}" < TIMESTAMP '{when}'""" if time else ""))
            self.sql.execute(f"CREATE OR REPLACE TEMP VIEW timestamps AS SELECT TIMESTAMP '{when}' - k * INTERVAL '{self.span.days} days' AS timestamp FROM range(1, {PAST + 1}) t(k)")
            found = self.sql.execute(self.task["sql"].replace("{timedelta}", self.task["timedelta"])).pl().drop_nulls()
            back = (np.datetime64(when, "us") - found[self.task["time_col"]].to_numpy().astype("datetime64[us]")) / np.timedelta64(self.span)
            self.answered[when] = lookup(found[self.task["entity_col"]]), back.round().astype(np.int64), found[self.task["target_col"]].to_numpy().astype(np.int64)
        return self.answered[when]

    def asked(self, key, when):
        """The task's question for the entity at each of the PAST windows before `when`, latest first."""
        rows, back, label = self.answers(when)
        at = rows.get(key, NONE)
        at = at[np.argsort(back[at], kind="stable")]
        labels, back = label[at], back[at]
        said = dict(zip(back.tolist(), labels.tolist(), strict=True))
        title = (f"## the question asked at earlier times: the {PAST} windows of {self.span.days} d before the prediction time, latest first, "
                 f"answered from the rows dated before it (- where it did not arise for this {self.task['entity_table']})")
        return ["", title, ", ".join({1: "yes", 0: "no"}.get(said.get(k), "-") for k in range(1, PAST + 1))] + ([f"yes in {sum(said.values())} of the {len(said)} windows where it arose"] if said else [])

    def record(self, key, when):
        vars(self).update(self.decide(when))  # columns, text, links, codes and digests as shown at `when`
        criterion = f"{self.task['description']} The window is the {self.span.days} days after the prediction time."
        asked = f"Question: {criterion}\n\n" if "question" in RULES else ""
        return dict(prompt=asked + self.evidence(key, when), criterion=criterion, options=["Yes", "No"])
