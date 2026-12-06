import json
from analysis.preprocessing import TelemetryPipeline
from analysis.visualization import ResearchAnalytics

if __name__ == '__main__':
    try:
        data, summary, stats = TelemetryPipeline().run()
        ResearchAnalytics(data).run()
        print(json.dumps(summary, indent=2))
        print(stats.to_string(index=False))
    except (OSError, ValueError) as exc:
        raise SystemExit(f'Analysis failed: {exc}')
