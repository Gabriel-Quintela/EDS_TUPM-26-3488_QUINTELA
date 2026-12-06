from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NUMERIC = ['run_id', 'context_length_tokens', 'batch_size', 'generated_tokens', 'tpot_ms', 'tokens_per_sec']
TEXT = ['serving_stack', 'gpu', 'model', 'outcome']

class TelemetryPipeline:
    def load(self, path):
        df = pd.read_csv(path)
        missing = set(NUMERIC + TEXT + ['benchmark_date']) - set(df.columns)
        if missing:
            raise ValueError(f'Missing columns: {sorted(missing)}')
        return df

    def standardize(self, df):
        df = df.copy()
        failures = {}
        for col in NUMERIC + ['benchmark_date']:
            before = df[col].notna()
            df[col] = (pd.to_datetime(df[col], errors='coerce') if col == 'benchmark_date'
                       else pd.to_numeric(df[col], errors='coerce'))
            failures[col] = int((before & df[col].isna()).sum())
        return df, failures

    def filter(self, df):
        # Proposed unique subset; confirm with instructor before final submission.
        return df.loc[(df.outcome == 'ok') & (df.serving_stack == 'vLLM') &
                      (df.gpu == 'NVIDIA H100 SXM')].copy()

    def clean(self, df):
        before = len(df)
        df = df.drop_duplicates().copy()
        duplicates = before - len(df)
        required = NUMERIC + TEXT + ['benchmark_date']
        before = len(df)
        df = df.dropna(subset=required).copy()
        missing = before - len(df)
        valid = np.isfinite(df[NUMERIC]).all(axis=1) & (df[NUMERIC] > 0).all(axis=1)
        for col in NUMERIC[:4]:
            valid &= df[col] % 1 == 0
        invalid = int((~valid).sum())
        df = df.loc[valid].copy()
        if df.run_id.duplicated().any():
            raise ValueError('Conflicting run IDs require review')
        if df.empty:
            raise ValueError('No valid observations in subset')
        df['workload_group'] = np.where(df.batch_size <= 8, 'Batch 1-8', 'Batch 16+')
        if df.workload_group.nunique() != 2:
            raise ValueError('Both comparison groups must be present')
        return df, dict(duplicates_removed=duplicates, missing_removed=missing, invalid_removed=invalid)

    def summarize(self, df):
        rows = []
        for group, part in df.groupby('workload_group'):
            for col in ['generated_tokens', 'context_length_tokens', 'tpot_ms', 'tokens_per_sec']:
                x = part[col].to_numpy(dtype=float)
                if len(x) < 2:
                    raise ValueError('Insufficient observations')
                rows.append(dict(group=group, variable=col, n=len(x), mean=np.mean(x), median=np.median(x), std=np.std(x, ddof=1), variance=np.var(x, ddof=1)))
        return pd.DataFrame(rows)

    def run(self, path=ROOT/'data/inference_benchmark_telemetry.csv'):
        raw = self.load(path)
        standardized, failures = self.standardize(raw)
        subset = self.filter(standardized)
        clean, removed = self.clean(subset)
        summary = dict(original_rows=len(raw), original_columns=len(raw.columns), original_duplicates=int(raw.duplicated().sum()), unique_run_ids=int(raw.run_id.nunique()), outcomes=raw.outcome.value_counts().to_dict(), missing_values=raw.isna().sum().to_dict(), conversion_failures=failures, filtered_rows=len(subset), excluded_by_filter=len(raw)-len(subset), **removed, final_rows=len(clean), groups=clean.workload_group.value_counts().to_dict())
        stats = self.summarize(clean)
        out = ROOT/'outputs/tables'
        out.mkdir(parents=True, exist_ok=True)
        clean.to_csv(ROOT/'data/cleaned_telemetry.csv', index=False)
        stats.to_csv(out/'descriptive_statistics.csv', index=False)
        (out/'cleaning_summary.json').write_text(json.dumps(summary, indent=2))
        return clean, summary, stats
