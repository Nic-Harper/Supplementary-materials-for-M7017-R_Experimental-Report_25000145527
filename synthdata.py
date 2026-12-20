"""
synthdata: build synthetic datasets for teaching and practice, and export
them as CSV files that load cleanly into jamovi (or JASP, SPSS, R, Excel).

You describe an imagined population one variable at a time. Each variable is
generated in the order you add it, so later variables (outcomes) can depend on
earlier ones (groups, scales, scores).

    from synthdata import Dataset

    ds = Dataset(n=120, seed=42, name="study_habits")
    ds.add_id("participant_id")
    ds.add_factor("condition", ["Control", "Treatment"])
    ds.add_normal("age", mean=21, sd=3, min=18, max=35, decimals=0)
    ds.add_outcome("exam_score", base=60, noise_sd=10,
                   effects={"condition": {"Treatment": 6}, "age": 0.5})
    df = ds.generate()
    ds.to_csv("outputs")          # writes study_habits.csv + a codebook

Only numpy and pandas are needed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

__all__ = ["Dataset", "to_long"]
__version__ = "1.0.0"


# --------------------------------------------------------------------------
# Internal record of each variable
# --------------------------------------------------------------------------
@dataclass
class _Spec:
    kind: str
    names: List[str]
    build: Callable[["Dataset", pd.DataFrame, np.random.Generator], Dict[str, Any]]
    measure: str                  # jamovi measure type: ID, Nominal, Ordinal, Continuous
    description: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)


def _round(x: np.ndarray, decimals: Optional[int]) -> np.ndarray:
    if decimals is None:
        return x
    x = np.round(x, decimals)
    return x.astype(int) if decimals == 0 else x


def _clip(x: np.ndarray, lo: Optional[float], hi: Optional[float]) -> np.ndarray:
    if lo is None and hi is None:
        return x
    return np.clip(x, -np.inf if lo is None else lo, np.inf if hi is None else hi)


# --------------------------------------------------------------------------
# Main class
# --------------------------------------------------------------------------
class Dataset:
    """A recipe for one synthetic dataset.

    Parameters
    ----------
    n : number of rows (participants, items, cases).
    seed : random seed. Same seed + same recipe = same data.
    name : used for the CSV filename.
    """

    def __init__(self, n: int, seed: Optional[int] = None, name: str = "synthetic_data"):
        if n < 1:
            raise ValueError("n must be at least 1")
        self.n = int(n)
        self.seed = seed
        self.name = name
        self._specs: List[_Spec] = []
        self._missing: List[Tuple[List[str], float, Optional[str], Optional[Dict]]] = []
        self.data: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _add(self, spec: _Spec) -> "Dataset":
        taken = {c for s in self._specs for c in s.names}
        for nm in spec.names:
            if nm in taken:
                raise ValueError(f"A column called '{nm}' already exists")
        self._specs.append(spec)
        return self

    @property
    def columns(self) -> List[str]:
        return [c for s in self._specs for c in s.names]

    # ------------------------------------------------------------------
    # Identifiers and groups
    # ------------------------------------------------------------------
    def add_id(self, name: str = "id", prefix: str = "", start: int = 1, width: int = 0) -> "Dataset":
        """A row identifier: 1, 2, 3... or e.g. P001, P002 with prefix='P', width=3."""
        def build(ds, df, rng):
            nums = np.arange(start, start + ds.n)
            if prefix or width:
                return {name: [f"{prefix}{i:0{width}d}" for i in nums]}
            return {name: nums}
        return self._add(_Spec("id", [name], build, "ID", "Row identifier"))

    def add_factor(self, name: str, levels: Sequence[str], probs: Optional[Sequence[float]] = None,
                   balanced: Optional[bool] = None, shuffle: bool = True,
                   crossed_with: Optional[Union[str, Sequence[str]]] = None,
                   ordered: bool = False) -> "Dataset":
        """A grouping variable (between-subjects factor or demographic category).

        balanced=True (the default when no probs are given) assigns equal-sized
        groups, as in a designed experiment. Give probs (e.g. [0.5, 0.4, 0.1])
        for randomly sampled categories instead.

        crossed_with='other_factor' balances this factor within each level of an
        earlier factor, giving a full factorial design (e.g. 2 x 3 with equal cells).
        ordered=True marks it as Ordinal in the codebook (e.g. Low/Medium/High).
        Numeric levels (e.g. [0, 10, 20] mg) are stored as numbers, so outcomes
        can also use them as a slope or in a formula.
        """
        levels = list(levels)
        if len(levels) < 2:
            raise ValueError("A factor needs at least two levels")
        if probs is not None:
            probs = np.asarray(probs, dtype=float)
            if len(probs) != len(levels):
                raise ValueError("probs must have one value per level")
            probs = probs / probs.sum()
        if balanced is None:
            balanced = probs is None
        numeric_levels = all(isinstance(v, (int, float, np.integer, np.floating))
                             and not isinstance(v, bool) for v in levels)
        cross = [crossed_with] if isinstance(crossed_with, str) else list(crossed_with or [])

        def balanced_draw(k, rng):
            reps = np.resize(np.array(levels, dtype=object), k)
            if shuffle:
                rng.shuffle(reps)
            return reps

        def build(ds, df, rng):
            if not balanced:
                out = rng.choice(np.array(levels, dtype=object), size=ds.n, p=probs)
            elif not cross:
                out = balanced_draw(ds.n, rng)
            else:
                out = np.empty(ds.n, dtype=object)
                for _, idx in df.groupby(cross, sort=False).indices.items():
                    out[idx] = balanced_draw(len(idx), rng)
            if numeric_levels:  # e.g. dose levels 0, 10, 20 stay usable as numbers
                out = pd.to_numeric(pd.Series(out)).to_numpy()
            return {name: out}

        desc = "Levels: " + ", ".join(map(str, levels))
        if probs is not None and not balanced:
            desc += " (probabilities " + ", ".join(f"{p:.2f}" for p in probs) + ")"
        elif balanced:
            desc += " (balanced" + (f" within {', '.join(cross)}" if cross else "") + ")"
        return self._add(_Spec("factor", [name], build, "Ordinal" if ordered else "Nominal", desc,
                               {"levels": levels}))

    # ------------------------------------------------------------------
    # Simple numeric predictors
    # ------------------------------------------------------------------
    def add_normal(self, name: str, mean: float = 0.0, sd: float = 1.0,
                   min: Optional[float] = None, max: Optional[float] = None,
                   decimals: Optional[int] = 2) -> "Dataset":
        """A normally distributed variable (e.g. age, height, IQ). Values are clipped to [min, max]."""
        def build(ds, df, rng):
            return {name: _round(_clip(rng.normal(mean, sd, ds.n), min, max), decimals)}
        return self._add(_Spec("normal", [name], build, "Continuous",
                               f"Normal(mean={mean}, sd={sd})" + _range_txt(min, max)))

    def add_uniform(self, name: str, low: float, high: float, decimals: Optional[int] = 2) -> "Dataset":
        """Evenly spread values between low and high (use decimals=0 for whole numbers, inclusive)."""
        def build(ds, df, rng):
            if decimals == 0:
                return {name: rng.integers(int(low), int(high) + 1, ds.n)}
            return {name: _round(rng.uniform(low, high, ds.n), decimals)}
        return self._add(_Spec("uniform", [name], build, "Continuous", f"Uniform({low}, {high})"))

    def add_correlated(self, means: Dict[str, float], sds: Dict[str, float],
                       corr: Union[float, Sequence[Sequence[float]]],
                       decimals: Optional[int] = 2,
                       min: Optional[float] = None, max: Optional[float] = None) -> "Dataset":
        """Several normal variables with a chosen population correlation.

        corr can be a single number (the same r between every pair) or a full
        correlation matrix in the same order as `means`.
            ds.add_correlated(means={"anxiety": 50, "stress": 30},
                              sds={"anxiety": 10, "stress": 8}, corr=0.5)
        """
        names = list(means)
        k = len(names)
        if isinstance(corr, (int, float)):
            R = np.full((k, k), float(corr))
            np.fill_diagonal(R, 1.0)
        else:
            R = np.asarray(corr, dtype=float)
        if R.shape != (k, k):
            raise ValueError(f"corr must be a {k}x{k} matrix")
        if np.any(np.linalg.eigvalsh(R) < -1e-10):
            raise ValueError("That correlation matrix is impossible (not positive semi-definite)")
        mu = np.array([means[v] for v in names], dtype=float)
        sd = np.array([sds[v] for v in names], dtype=float)
        cov = R * np.outer(sd, sd)

        def build(ds, df, rng):
            X = rng.multivariate_normal(mu, cov, ds.n)
            return {v: _round(_clip(X[:, i], min, max), decimals) for i, v in enumerate(names)}
        desc = "Correlated normals; r matrix " + np.array2string(R, precision=2, separator=",").replace("\n", "")
        return self._add(_Spec("correlated", names, build, "Continuous", desc))

    # ------------------------------------------------------------------
    # Questionnaires
    # ------------------------------------------------------------------
    def add_likert(self, name: str, n_items: int = 5, points: int = 5,
                   mean: float = 0.0, effects: Optional[Dict] = None,
                   loading: float = 0.7, reverse_items: Sequence[int] = (),
                   score: Optional[str] = "mean", item_names: Optional[Sequence[str]] = None,
                   score_name: Optional[str] = None, reverse_score_items: bool = True) -> "Dataset":
        """A questionnaire scale: several Likert items driven by one latent trait.

        n_items : number of items (columns name_1 ... name_k)
        points  : response options (5 means 1-5, 7 means 1-7)
        mean    : where the average person sits on the latent trait, in SD units
                  (0 is the middle of the scale, +1 leans toward agreement).
        effects : shifts to the latent trait from earlier variables, in SD units,
                  same format as add_outcome, e.g. {"condition": {"Treatment": 0.5}}
        loading : how strongly each item reflects the trait (0-1). Higher means
                  more reliable (bigger Cronbach's alpha). 0.7 with 5 items gives
                  alpha of roughly .80.
        reverse_items : 1-based item numbers that are worded the other way.
        score   : "mean", "sum" or None, adds a scale score column.
        reverse_score_items : if True the scale score reverse-codes those items
                  first (the raw item columns stay as answered, so students can
                  practise reverse-scoring in jamovi).
        """
        if not 0 < loading < 1:
            raise ValueError("loading must be between 0 and 1")
        items = list(item_names) if item_names else [f"{name}_{i}" for i in range(1, n_items + 1)]
        n_items = len(items)
        rev = set(reverse_items)
        score_col = score_name or (f"{name}_{score}" if score else None)
        cols = items + ([score_col] if score_col else [])
        # thresholds that turn a standard normal into roughly symmetric categories
        cuts = np.linspace(-1.0, 1.0, points - 1) * (1.2 if points <= 5 else 1.6)

        def build(ds, df, rng):
            latent = mean + _linear_effects(df, effects or {}, ds.n) + rng.normal(size=ds.n)
            out = {}
            resid = np.sqrt(1 - loading ** 2)
            for i, col in enumerate(items, start=1):
                sign = -1 if i in rev else 1
                y = sign * loading * latent + resid * rng.normal(size=ds.n)
                out[col] = np.searchsorted(cuts, y) + 1
            if score_col:
                M = np.column_stack([
                    (points + 1 - out[c]) if (reverse_score_items and i in rev) else out[c]
                    for i, c in enumerate(items, start=1)])
                out[score_col] = np.round(M.mean(1), 2) if score == "mean" else M.sum(1)
            return out

        desc = f"{n_items}-item {points}-point Likert scale (loading {loading})"
        if rev:
            desc += f"; reverse-worded items: {sorted(rev)}"
        spec = _Spec("likert", cols, build, "Ordinal", desc,
                     {"items": items, "score_col": score_col})
        return self._add(spec)

    # ------------------------------------------------------------------
    # Outcomes
    # ------------------------------------------------------------------
    def add_outcome(self, name: str, base: float = 0.0, effects: Optional[Dict] = None,
                    noise_sd: float = 1.0, decimals: Optional[int] = 2,
                    min: Optional[float] = None, max: Optional[float] = None,
                    noise: str = "normal", center: bool = True,
                    formula: Optional[Callable[[pd.DataFrame], np.ndarray]] = None) -> "Dataset":
        """A continuous outcome = base + effects + random noise.

        effects maps earlier column names to their effect:
          - factor:   {"condition": {"Treatment": 5, "Waitlist": 2}}
                      shifts relative to the unnamed (reference) level.
          - numeric:  {"age": 0.5} adds 0.5 per unit of age. With center=True
                      (default) the predictor is centred first, so `base` is the
                      expected score for an average person in the reference group.
          - interaction: {("condition", "gender"): {("Treatment", "Female"): 3}}
                      adds 3 only for that combination. A (factor, numeric) pair
                      like {("condition", "age"): {"Treatment": 0.4}} gives a
                      different age slope in the Treatment group.
        noise : "normal" or "skewed" (right-skewed, same SD) for realism.
        formula : optional function(df) -> array added on top, for anything else
                  (e.g. lambda d: 2 * np.maximum(d["wait"] - 15, 0)).
        """
        def build(ds, df, rng):
            mu = base + _linear_effects(df, effects or {}, ds.n, center=center)
            if formula is not None:
                mu = mu + np.asarray(formula(df), dtype=float)
            if noise == "normal":
                e = rng.normal(0, noise_sd, ds.n)
            elif noise == "skewed":
                g = rng.gamma(2.0, 1.0, ds.n)
                e = (g - 2.0) / np.sqrt(2.0) * noise_sd
            else:
                raise ValueError("noise must be 'normal' or 'skewed'")
            return {name: _round(_clip(mu + e, min, max), decimals)}
        desc = f"Outcome: base {base}, noise SD {noise_sd}" + _effects_txt(effects) + _range_txt(min, max)
        return self._add(_Spec("outcome", [name], build, "Continuous", desc))

    def add_binary_outcome(self, name: str, base_prob: float = 0.5, effects: Optional[Dict] = None,
                           labels: Tuple[Any, Any] = (0, 1), center: bool = True) -> "Dataset":
        """A yes/no outcome from a logistic model (for chi-square or logistic regression).

        base_prob : probability of the second label for the reference/average person.
        effects   : log-odds changes, same format as add_outcome. A value of 0.69
                    roughly doubles the odds; -0.69 halves them.
        labels    : what to write, e.g. ("No", "Yes") or (0, 1).
        """
        if not 0 < base_prob < 1:
            raise ValueError("base_prob must be between 0 and 1")
        b0 = np.log(base_prob / (1 - base_prob))

        def build(ds, df, rng):
            eta = b0 + _linear_effects(df, effects or {}, ds.n, center=center)
            p = 1 / (1 + np.exp(-eta))
            y = rng.random(ds.n) < p
            return {name: np.where(y, labels[1], labels[0])}
        desc = f"Binary ({labels[0]}/{labels[1]}): P({labels[1]})={base_prob} at reference" + _effects_txt(effects, "log-odds")
        return self._add(_Spec("binary", [name], build, "Nominal", desc))

    def add_count_outcome(self, name: str, base_rate: float = 3.0, effects: Optional[Dict] = None,
                          center: bool = True) -> "Dataset":
        """A count (0, 1, 2, ...) from a Poisson model, e.g. number of errors.

        effects are multiplicative on the log scale: 0.69 doubles the rate.
        """
        def build(ds, df, rng):
            lam = base_rate * np.exp(_linear_effects(df, effects or {}, ds.n, center=center))
            return {name: rng.poisson(lam)}
        desc = f"Count: Poisson rate {base_rate} at reference" + _effects_txt(effects, "log-rate")
        return self._add(_Spec("count", [name], build, "Continuous", desc))

    def add_repeated(self, name: str, conditions: Sequence[str], means: Dict[str, float],
                     effects: Optional[Dict] = None, subject_sd: float = 5.0, noise_sd: float = 5.0,
                     decimals: Optional[int] = 2, min: Optional[float] = None,
                     max: Optional[float] = None, by_group: Optional[Dict] = None,
                     sep: str = "_") -> "Dataset":
        """A within-subjects (repeated measures) outcome in WIDE format, the
        layout jamovi's Repeated Measures ANOVA and paired t-test expect.

        conditions : e.g. ["pre", "post", "followup"] -> columns score_pre, score_post...
        means      : population mean at each condition {"pre": 50, "post": 55, ...}
        effects    : between-subject shifts applied to every condition (same format
                     as add_outcome), e.g. {"group": {"Treatment": 2}}
        by_group   : condition-specific extras for a mixed design (interaction),
                     e.g. {"group": {"Treatment": {"post": 6, "followup": 4}}}
        subject_sd : how much people differ from each other (stable across conditions).
                     Bigger relative to noise_sd = higher correlation between conditions.
        noise_sd   : occasion-to-occasion variation within a person.
        """
        conditions = list(conditions)
        cols = [f"{name}{sep}{c}" for c in conditions]

        def build(ds, df, rng):
            person = rng.normal(0, subject_sd, ds.n) + _linear_effects(df, effects or {}, ds.n)
            out = {}
            for c, col in zip(conditions, cols):
                mu = means[c] + person
                for var, lvl_map in (by_group or {}).items():
                    for lvl, cond_map in lvl_map.items():
                        mu = mu + np.where(df[var].to_numpy() == lvl, cond_map.get(c, 0.0), 0.0)
                y = mu + rng.normal(0, noise_sd, ds.n)
                out[col] = _round(_clip(y, min, max), decimals)
            return out
        r = subject_sd ** 2 / (subject_sd ** 2 + noise_sd ** 2)
        desc = ("Repeated measure; means " + ", ".join(f"{c}={means[c]}" for c in conditions)
                + f"; subject SD {subject_sd}, noise SD {noise_sd} (expected r between conditions ~{r:.2f})")
        return self._add(_Spec("repeated", cols, build, "Continuous", desc,
                               {"conditions": conditions, "stem": name}))

    def add_derived(self, name: str, func: Callable[[pd.DataFrame], Any],
                    measure: str = "Continuous", description: str = "") -> "Dataset":
        """Any column computed from earlier ones, e.g. a median split or a BMI.
            ds.add_derived("age_group", lambda d: np.where(d.age < 25, "Under 25", "25+"),
                           measure="Nominal")
        """
        def build(ds, df, rng):
            return {name: np.asarray(func(df))}
        return self._add(_Spec("derived", [name], build, measure, description or "Derived column"))

    # ------------------------------------------------------------------
    # Missing data
    # ------------------------------------------------------------------
    def add_missing(self, columns: Union[str, Sequence[str]], rate: float = 0.05,
                    depends_on: Optional[str] = None, strength: float = 1.0) -> "Dataset":
        """Blank out a share of values in some columns (applied after everything is generated).

        rate : proportion missing in each column (0.05 = 5%).
        depends_on : optional numeric column. Higher values on it make
                     missingness more likely (missing at random, MAR) rather than
                     completely at random (MCAR). strength scales that link.
        """
        cols = [columns] if isinstance(columns, str) else list(columns)
        if not 0 <= rate < 1:
            raise ValueError("rate must be between 0 and 1")
        self._missing.append((cols, rate, depends_on, {"strength": strength}))
        return self

    # ------------------------------------------------------------------
    # Generate / export
    # ------------------------------------------------------------------
    def generate(self, seed: Optional[int] = None) -> pd.DataFrame:
        """Create the data. Pass a different seed to draw a fresh sample from the same population."""
        rng = np.random.default_rng(self.seed if seed is None else seed)
        df = pd.DataFrame(index=range(self.n))
        for spec in self._specs:
            try:
                cols = spec.build(self, df, rng)
            except KeyError as e:
                raise KeyError(f"'{spec.names[0]}' refers to column {e} which has not been "
                               f"added yet. Add variables before anything that depends on them.") from None
            for k, v in cols.items():
                df[k] = v
        for cols, rate, dep, opts in self._missing:
            for c in cols:
                if c not in df:
                    raise KeyError(f"add_missing: no column called '{c}'")
                if dep is None:
                    p = np.full(self.n, rate)
                else:
                    z = df[dep].astype(float)
                    z = ((z - z.mean()) / z.std(ddof=0)).fillna(0).to_numpy()
                    w = np.exp(opts["strength"] * z)
                    p = np.clip(rate * w / w.mean(), 0, 0.95)
                mask = rng.random(self.n) < p
                if mask.any():
                    if pd.api.types.is_integer_dtype(df[c]):
                        df[c] = df[c].astype("Int64")
                    df.loc[mask, c] = pd.NA
        self.data = df
        return df

    def codebook(self) -> pd.DataFrame:
        """A table describing every column: type, suggested jamovi measure type and how it was made."""
        rows = []
        for s in self._specs:
            for c in s.names:
                measure = s.measure
                desc = s.description
                if s.kind == "likert" and c == s.extra.get("score_col"):
                    measure, desc = "Continuous", f"Scale score ({c.rsplit('_', 1)[-1]}) of {', '.join(s.extra['items'])}"
                rows.append({"variable": c, "kind": s.kind, "jamovi_measure_type": measure,
                             "description": desc})
        cb = pd.DataFrame(rows)
        if self._missing:
            miss = {c: r for cols, r, _, _ in self._missing for c in cols}
            cb["missing_rate"] = cb["variable"].map(miss).fillna(0.0)
        return cb

    def to_csv(self, folder: Union[str, Path] = ".", filename: Optional[str] = None,
               codebook: bool = True, overwrite: bool = True) -> Path:
        """Write the data as a jamovi-ready CSV (UTF-8, comma separated, blanks for missing).

        Also writes <name>_codebook.csv next to it unless codebook=False.
        Returns the path of the data file.
        """
        if self.data is None:
            self.generate()
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (filename or f"{self.name}.csv")
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} already exists (set overwrite=True to replace it)")
        self.data.to_csv(path, index=False, na_rep="", encoding="utf-8")
        if codebook:
            self.codebook().to_csv(path.with_name(path.stem + "_codebook.csv"), index=False)
        return path

    def summary(self) -> pd.DataFrame:
        """Quick check: count, missing, mean/SD for numbers, level counts for categories."""
        if self.data is None:
            self.generate()
        rows = []
        for c in self.data.columns:
            s = self.data[c]
            row = {"variable": c, "n": int(s.notna().sum()), "missing": int(s.isna().sum())}
            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                row.update(mean=round(float(s.mean()), 2), sd=round(float(s.std()), 2),
                           min=s.min(), max=s.max())
            else:
                row["levels"] = ", ".join(f"{k}: {v}" for k, v in s.value_counts().items())
            rows.append(row)
        return pd.DataFrame(rows).set_index("variable")

    def __repr__(self) -> str:
        return f"Dataset(name={self.name!r}, n={self.n}, seed={self.seed}, columns={self.columns})"


# --------------------------------------------------------------------------
# Effects engine
# --------------------------------------------------------------------------
def _is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _linear_effects(df: pd.DataFrame, effects: Dict, n: int, center: bool = True) -> np.ndarray:
    total = np.zeros(n)
    for key, val in effects.items():
        if isinstance(key, tuple):
            total += _interaction(df, key, val, center)
            continue
        col = df[key]
        if isinstance(val, dict):
            v = col.to_numpy()
            for lvl, shift in val.items():
                total += np.where(v == lvl, float(shift), 0.0)
        elif _is_numeric(col):
            x = col.astype(float).to_numpy()
            if center:
                x = x - np.nanmean(x)
            total += float(val) * np.nan_to_num(x)
        else:
            raise ValueError(f"Effect for categorical '{key}' must be a dict of level: shift")
    return total


def _interaction(df: pd.DataFrame, key: Tuple[str, ...], val: Dict, center: bool) -> np.ndarray:
    cols = [df[k] for k in key]
    numeric = [_is_numeric(c) for c in cols]
    if len(key) == 2 and numeric[1] and not numeric[0]:
        # factor x numeric: group-specific slope
        g = cols[0].to_numpy()
        x = cols[1].astype(float).to_numpy()
        if center:
            x = x - np.nanmean(x)
        out = np.zeros(len(df))
        for lvl, slope in val.items():
            out += np.where(g == lvl, float(slope) * x, 0.0)
        return out
    if all(numeric):
        prod = np.ones(len(df))
        for c in cols:
            x = c.astype(float).to_numpy()
            prod *= (x - np.nanmean(x)) if center else x
        return float(val) * prod
    out = np.zeros(len(df))
    arrays = [c.to_numpy() for c in cols]
    for combo, shift in val.items():
        mask = np.ones(len(df), dtype=bool)
        for a, lvl in zip(arrays, combo):
            mask &= a == lvl
        out += np.where(mask, float(shift), 0.0)
    return out


def _effects_txt(effects: Optional[Dict], unit: str = "") -> str:
    if not effects:
        return ""
    parts = []
    for k, v in effects.items():
        k = " x ".join(k) if isinstance(k, tuple) else k
        parts.append(f"{k} {v}")
    return "; effects" + (f" ({unit})" if unit else "") + ": " + "; ".join(parts)


def _range_txt(lo, hi) -> str:
    if lo is None and hi is None:
        return ""
    return f"; limited to [{'' if lo is None else lo}, {'' if hi is None else hi}]"


# --------------------------------------------------------------------------
# Reshaping helper
# --------------------------------------------------------------------------
def to_long(df: pd.DataFrame, stem: str, id_col: str, sep: str = "_",
            condition_name: str = "condition", value_name: Optional[str] = None) -> pd.DataFrame:
    """Turn wide repeated-measures columns (score_pre, score_post) into long format
    (one row per person per condition), e.g. for mixed models or plotting."""
    wide_cols = [c for c in df.columns if c.startswith(stem + sep)]
    if not wide_cols:
        raise KeyError(f"No columns start with '{stem}{sep}'")
    keep = [c for c in df.columns if c not in wide_cols]
    long = df.melt(id_vars=keep, value_vars=wide_cols, var_name=condition_name,
                   value_name=value_name or stem)
    order = [c[len(stem) + len(sep):] for c in wide_cols]
    long[condition_name] = pd.Categorical(long[condition_name].str[len(stem) + len(sep):],
                                          categories=order, ordered=True)
    long = long.sort_values([id_col, condition_name], kind="stable").reset_index(drop=True)
    long[condition_name] = long[condition_name].astype(str)
    return long
