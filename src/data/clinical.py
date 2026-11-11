"""Clinical inputs for tabular and four-field token models.

Only the four declared inputs are read. Labels/status/UUIDs are never features.
Returned rows preserve DataFrame order: align audio features by UUID BEFORE
calling this module. Missing entries have placeholder zero plus mask=1; zero
alone never indicates missingness. No fitting occurs in encode_clinical().
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd

CLINICAL_FIELDS = ("age", "gender", "respiratory_condition", "fever_muscle_pain")
GENDER_CODES = {"female": 0, "male": 1, "other": 2, "unknown": 3}


def encode_clinical(df):
    """Return (values float32[N,4], missing_mask bool[N,4]).

    Age stays in years. Gender codes are categorical IDs, NOT an ordinal scale;
    use embeddings or one-hot encoding downstream. Unseen nonempty gender is
    code 3 (observed unknown), distinct from missing. Boolean fields accept
    True/False, 0/1 and their string forms. Invalid ages/booleans raise errors
    rather than silently converting bad data into healthy/negative observations.
    """
    absent = set(CLINICAL_FIELDS) - set(df.columns)
    if absent:
        raise ValueError(f"Missing clinical columns: {sorted(absent)}")
    frame = df.loc[:, CLINICAL_FIELDS].copy()
    # Whitespace-only CSV cells count as missing; 'unknown' remains observed.
    frame = frame.replace(r"^\s*$", np.nan, regex=True)
    mask = frame.isna().to_numpy(dtype=bool)
    values = np.zeros((len(frame), 4), dtype=np.float32)
    age = pd.to_numeric(frame.age, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    bad = ~mask[:, 0] & (~np.isfinite(age) | (age < 0) | (age > 120))
    if bad.any():
        raise ValueError("Observed age must be finite numeric years in [0, 120]")
    values[:, 0] = np.where(mask[:, 0], 0, age)
    for i, value in enumerate(frame.gender):
        if not mask[i, 1]:
            values[i, 1] = GENDER_CODES.get(str(value).strip().lower(), 3)
    boolean_codes = {"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0}
    for j, field in enumerate(CLINICAL_FIELDS[2:], 2):
        for i, value in enumerate(frame[field]):
            if mask[i, j]:
                continue
            key = str(value).strip().lower()
            if key not in boolean_codes:
                raise ValueError(f"Invalid {field} value at row position {i}: {value!r}")
            values[i, j] = boolean_codes[key]
    return values, mask


@dataclass
class ClinicalPreprocessor:
    """Fit age statistics on TRAINING rows only; reuse for validation/test.

    Missing age becomes standardized zero (training mean) but retains its mask.
    If training has no observed ages, use fixed mean=0/scale=1. Constant training
    ages also use scale=1. No categories or statistics are learned from test data.
    """
    age_mean: float = 0.0
    age_scale: float = 1.0
    fitted: bool = False

    def fit(self, train_df):
        values, missing = encode_clinical(train_df)
        if len(values) == 0:
            raise ValueError("Cannot fit on an empty training set")
        ages = values[~missing[:, 0], 0].astype(np.float64)
        self.age_mean = float(ages.mean()) if len(ages) else 0.0
        scale = float(ages.std(ddof=0)) if len(ages) else 0.0
        self.age_scale = scale if scale > 0 else 1.0
        self.fitted = True
        return self

    def transform(self, df):
        if not self.fitted:
            raise RuntimeError("Call fit(training_rows) before transform")
        values, missing = encode_clinical(df)
        values[:, 0] = np.where(missing[:, 0], 0,
                                (values[:, 0] - self.age_mean) / self.age_scale)
        return values, missing

    def state_dict(self):
        if not self.fitted:
            raise RuntimeError("Preprocessor has not been fitted")
        return {"version": 1, "fields": list(CLINICAL_FIELDS),
                "age_mean": self.age_mean, "age_scale": self.age_scale}

    @classmethod
    def from_state_dict(cls, state):
        if state.get("version") != 1 or state.get("fields") != list(CLINICAL_FIELDS):
            raise ValueError("Incompatible clinical preprocessing schema")
        mean, scale = float(state["age_mean"]), float(state["age_scale"])
        if not np.isfinite(mean) or not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid age scaling state")
        return cls(mean, scale, True)
