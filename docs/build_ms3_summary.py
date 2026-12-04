"""Build the MS3 reviewer summary from the real-data training report."""

import argparse
import json
from pathlib import Path

from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Path to the real-data training report JSON")
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    ablation = report["gtfs_ablation"]
    mae = report["holdout_mae"]
    if ablation["status"] != "complete":
        parser.error("The MS3 summary requires a completed real-data paired GTFS comparison")
    styles = getSampleStyleSheet()
    story = []

    def add(text, style="BodyText"):
        story.append(Paragraph(text, styles[style]))

    add("MS3: Predicting Pedestrian Flow", "Title")
    add("Timo Schlumpf | gaeja / P15 | Local evidence collected 4 December 2026")
    add("1. What was achieved", "Heading2")
    add(
        f"<b>Static GTFS did not improve this holdout.</b> The paired MAE was "
        f"{ablation['mae']['without_gtfs']:.2f} without scheduled arrivals and "
        f"{ablation['mae']['with_gtfs']:.2f} with them (delta {ablation['delta_mae']:+.2f}). "
        f"Both models trained on the same {ablation['training_rows']:,} hours and were evaluated "
        f"on the same {ablation['holdout_rows']:,} hours, {report['holdout']['start'][:10]} to "
        f"{report['holdout']['end'][:10]} UTC. This measures one short window with observed "
        "November schedule vintages. It does not establish whether transit is useful in other "
        "periods or whether delays and occupancy would help. No earlier feed publication was assumed."
    )
    add(
        "<b>Training and evaluation.</b> The CLI reads the MS2 Parquet snapshot. It compares "
        "two fixed histogram-boosted regressors on pre-holdout validation, refits the winner on "
        "eligible rows and assesses it on an untouched holdout. Counts are eligible only after the "
        "interval ends plus the assumed 24-hour publication delay. Historical count revisions "
        "remain unverified. The train/validation and train/holdout boundaries include the "
        "10-minute decision lead time."
    )
    add(
        f"<b>Registered lag/calendar model.</b> It trained on {report['training']['rows']:,} hours "
        f"and scored {mae['model']:.2f} MAE versus {mae['weekly']:.2f} for weekly naive and "
        f"{mae['persistence']:.2f} for persistence on the same holdout. The better-baseline "
        f"threshold was {report['success_threshold_mae']:.2f}. The paired GTFS models were "
        "diagnostic only; the registered candidate uses the broader count history. Live forecasts "
        "still use the MS2 baseline."
    )
    add(
        "<b>Reproducibility and operations.</b> MLflow stores parameters, validation and holdout "
        "metrics, model versions and per-hour holdout scores. The training report records the input "
        "content hash and time windows. The daily workflow restores the feature store and registry "
        "from GitHub artifacts and publishes the updated registry with 30-day retention. "
        "Training and reload were tested locally; the new workflow has not been verified on GitHub."
    )
    add(
        "<b>Start here:</b> README.md for commands and numbers, src/gaeja/training.py for the "
        "split and registry logic, and .github/workflows/training.yml for scheduled retraining."
    )
    add("2. Response to reviews", "Heading2")
    add(
        "Only MS1 reviewer and editorial feedback was available in the workspace; MS2 review "
        "responses cannot be completed without those documents. See the MS2 summary for the full "
        "MS1 responses. The following MS1 carry-over items are resolved or updated here:"
    )
    add(
        "<b>A1 / B5 - Changed.</b> MS3 reports the better-baseline threshold on common holdout rows. "
        "<b>A2 - Partly.</b> Historical counts use an explicit delay; live runs still use recorded "
        "first-seen times and do not assume lag 1 is available."
    )
    add(
        "<b>E1 - Partly.</b> The November imports support a paired comparison, but earlier feed "
        "publication is not established; earlier hours stay without GTFS."
    )
    add(
        "<b>B2 / E2 - Changed.</b> Tested the aggregate scheduled-arrivals feature on shared, "
        "point-in-time rows. It did not improve MAE. Per-event encoding, delay and occupancy "
        "remain out of scope for this milestone."
    )
    SimpleDocTemplate(str(Path(__file__).with_name("ms3_summary.pdf"))).build(story)


if __name__ == "__main__":
    main()
