import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from validation.controllers import reanalyze_handoff
from validation.controllers.reanalyze_handoff import FIELDS


def _write_run(directory: Path) -> None:
    paired = dict.fromkeys(FIELDS, "")
    paired.update({
        "upstream_session_id": "s1", "upstream_pass_id": "1", "downstream_pass_id": "7",
        "upstream_color": "red", "downstream_color": "red", "color_correct": "1",
        "handoff_status": "fifo_paired", "travel_time_s": "4.0",
    })
    lines = [",".join(FIELDS), ",".join(str(paired[field]) for field in FIELDS)]
    (directory / "handoff_results.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    events = [
        {"direction": "received", "kind": "plate_detected", "session_id": "s1",
         "upstream_pass_id": 1, "color": "red"},
        {"direction": "received", "kind": "plate_detected", "session_id": "s1",
         "upstream_pass_id": 2, "color": "blue"},
    ]
    (directory / "mqtt_events.jsonl").write_text(
        "\n".join(json.dumps(event) for event in events), encoding="utf-8"
    )
    (directory / "handoff_summary.json").write_text("{}", encoding="utf-8")


class ReanalyzeHandoffTest(unittest.TestCase):
    def test_counts_fifo_paired_rows(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            _write_run(directory)
            with mock.patch.object(sys, "argv", ["reanalyze", str(directory)]), \
                    mock.patch("builtins.print"):
                reanalyze_handoff.main()
            summary = json.loads((directory / "handoff_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["upstream_received"], 2)
            self.assertEqual(summary["fifo_paired"], 1)
            self.assertEqual(summary["downstream_missing"], 1)
            self.assertEqual(summary["color_agreement_count"], 1)
            self.assertEqual(summary["fifo_pairing_rate"], 0.5)
            self.assertEqual(summary["travel_time_median_s"], 4.0)
            report = (directory / "handoff_analysis_summary.md").read_text(encoding="utf-8")
            self.assertIn("| FIFO 配對（身分未驗證） | 1 |", report)


if __name__ == "__main__":
    unittest.main()
