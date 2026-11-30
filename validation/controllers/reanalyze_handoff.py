"""Control rebuilding a handoff report from saved result rows."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from validation.models.csv_io import read_csv
from validation.views.reporting import render_handoff_report


FIELDS = [
    "upstream_session_id", "upstream_pass_id", "downstream_pass_id",
    "lap_id", "sequence", "upstream_color", "downstream_color",
    "color_correct", "handoff_status", "travel_time_s",
    "upstream_confidence", "downstream_confidence", "downstream_tracker_ids",
    "upstream_published_at", "downstream_mqtt_received_at", "mqtt_delay_ms",
    "downstream_first_seen_at", "downstream_locked_at",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    directory = args.output_directory.resolve()
    rows = read_csv(directory / "handoff_results.csv")
    events = [
        json.loads(line)
        for line in (directory / "mqtt_events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    received = [
        event for event in events
        if event.get("direction") == "received"
        and event.get("kind") in {"plate_detected", "plate_locked"}
    ]
    represented = {
        (str(row.get("upstream_session_id", "")), str(row.get("upstream_pass_id", "")))
        for row in rows if str(row.get("upstream_pass_id", "")).strip()
    }
    for event in received:
        key = (str(event.get("session_id", "")), str(event.get("upstream_pass_id", "")))
        if key in represented:
            continue
        rows.append({
            "upstream_session_id": event.get("session_id", ""),
            "upstream_pass_id": event.get("upstream_pass_id", ""),
            "downstream_pass_id": "",
            "lap_id": event.get("lap_id", ""),
            "sequence": event.get("sequence", ""),
            "upstream_color": event.get("color", ""),
            "downstream_color": "",
            "color_correct": "",
            "handoff_status": "downstream_missing",
            "travel_time_s": "",
            "upstream_confidence": event.get("confidence", ""),
            "downstream_confidence": "",
            "downstream_tracker_ids": "",
            "upstream_published_at": event.get("timestamp", ""),
            "downstream_mqtt_received_at": event.get("received_at", ""),
            "mqtt_delay_ms": "",
            "downstream_first_seen_at": "",
            "downstream_locked_at": "",
        })
        represented.add(key)

    def status_count(status: str) -> int:
        return sum(row.get("handoff_status") == status for row in rows)

    fifo_paired = [row for row in rows if row.get("handoff_status") == "fifo_paired"]
    color_agreement = sum(str(row.get("color_correct")) == "1" for row in fifo_paired)
    travel = [float(row["travel_time_s"]) for row in fifo_paired if row.get("travel_time_s")]
    summary_path = directory / "handoff_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    sent = len(received)
    summary.update({
        "upstream_received": sent,
        "fifo_paired": len(fifo_paired),
        "color_agreement_count": color_agreement,
        "identity_unverified_count": len(fifo_paired),
        "downstream_missing": status_count("downstream_missing"),
        "downstream_extra": status_count("downstream_extra"),
        "removed_between_cameras": status_count("removed_between_cameras"),
        "removed_at_upstream": status_count("removed_at_upstream"),
        "removed_at_downstream": status_count("removed_at_downstream"),
        "fifo_pairing_rate": len(fifo_paired) / sent if sent else None,
        "color_agreement_rate_among_fifo_pairs": (
            color_agreement / len(fifo_paired) if fifo_paired else None
        ),
        "travel_time_median_s": statistics.median(travel) if travel else None,
    })
    with (directory / "handoff_results.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (directory / "handoff_analysis_summary.md").write_text(
        render_handoff_report(summary, rows), encoding="utf-8"
    )
    print(directory / "handoff_analysis_summary.md")


if __name__ == "__main__":
    main()
