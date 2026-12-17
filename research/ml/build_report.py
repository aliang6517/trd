"""Assemble REPORT.md from out/holdout_tables.md + static narrative."""
from pathlib import Path
here = Path(__file__).parent
tables = (here / "out" / "holdout_tables.md").read_text()
head = (here / "report_head.md").read_text()
(here / "REPORT.md").write_text(head + "\n\n# Appendix: generated tables\n\n" + tables)
