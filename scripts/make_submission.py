"""Build the final-project submission ZIP in the layout and file names the course asks for.

    FrozenWeights_Parameter-Efficient_Fine-Tuning_Final_Submission_<DATE>.zip
      FrozenWeights_Parameter-Efficient_Fine-Tuning_Final_Report_<DATE>.pdf
      FrozenWeights_Parameter-Efficient_Fine-Tuning_Final_Slides_<DATE>.pptx
      FrozenWeights_Parameter-Efficient_Fine-Tuning_Final_Presentation_<DATE>.mp4
      Code_Repository/            every file committed to git at HEAD (git archive)
      Data/Data_Access_Instructions.txt

The report, slides and video are not tracked by git; pass their paths, or leave them in
docs/final/ where the newest matching file is picked up. Code_Repository/ comes from the last
commit, so commit (and push) first: the script warns if the working tree has uncommitted changes.
Virtual environments, datasets and model checkpoints are never included (they are not committed).

Usage (from anywhere):
    python scripts/make_submission.py --date 12_09_2026
    python scripts/make_submission.py --date 12_09_2026 --video ~/Movies/talk.mp4 --out-dir ~/Desktop
"""

from __future__ import annotations

import argparse
import io
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PREFIX = "FrozenWeights_Parameter-Efficient_Fine-Tuning"
FINAL_DIR = REPO / "docs" / "final"


def newest(pattern: str) -> Path | None:
    """Most recently modified file in docs/final/ matching pattern, or None."""
    files = sorted(FINAL_DIR.glob(pattern), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def git(*args: str) -> bytes:
    """Run a git command in the repo and return its output."""
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True).stdout


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default=time.strftime("%m_%d_%Y"), help="date in file names, MM_DD_YYYY (default: today)")
    ap.add_argument("--report", type=Path, default=None, help="default: newest docs/final/*Final_Report*.pdf")
    ap.add_argument("--slides", type=Path, default=None, help="default: newest docs/final/*.pptx")
    ap.add_argument("--video", type=Path, default=None, help="default: newest docs/final/*.mp4")
    ap.add_argument("--out-dir", type=Path, default=REPO.parent, help="where to write the ZIP (default: next to the repo)")
    args = ap.parse_args()

    report = args.report or newest("*Final_Report*.pdf")
    slides = args.slides or newest("*.pptx")
    video = args.video or newest("*.mp4")
    if not report or not report.exists():
        sys.exit("No report PDF found: pass --report PATH")
    if not slides or not slides.exists():
        sys.exit("No slides found: pass --slides PATH")

    # Code_Repository/ is the last commit, so uncommitted edits would silently be left out.
    dirty = git("status", "--porcelain", "--untracked-files=no").decode().strip()
    if dirty:
        print("WARNING: uncommitted changes to tracked files are NOT in the ZIP (it uses the last commit):")
        print("  " + dirty.replace("\n", "\n  "))
    head = git("rev-parse", "--short", "HEAD").decode().strip()

    name = f"{PREFIX}_Final_Submission_{args.date}"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / name
        root.mkdir()

        # Standalone deliverables, renamed to the required pattern.
        shutil.copy2(report, root / f"{PREFIX}_Final_Report_{args.date}.pdf")
        shutil.copy2(slides, root / f"{PREFIX}_Final_Slides_{args.date}.pptx")
        if video and video.exists():
            shutil.copy2(video, root / f"{PREFIX}_Final_Presentation_{args.date}.mp4")
        else:
            print("WARNING: no presentation video found; pass --video PATH once it is recorded.")

        # Clean copy of the repository: committed files only.
        # The archive is our own git output; the "data" filter is used where Python supports it (3.11.4+).
        safe = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        with tarfile.open(fileobj=io.BytesIO(git("archive", "--format=tar", "HEAD"))) as tar:
            tar.extractall(root / "Code_Repository", **safe)

        (root / "Data").mkdir()
        shutil.copy2(REPO / "data" / "Data_Access_Instructions.txt", root / "Data")

        args.out_dir.mkdir(parents=True, exist_ok=True)
        zip_path = Path(shutil.make_archive(str(args.out_dir / name), "zip", root_dir=tmp, base_dir=name))

    print(f"wrote {zip_path} ({zip_path.stat().st_size / 1024**2:.1f} MB, code from commit {head})")
    print(f"  report: {report.name}\n  slides: {slides.name}\n  video:  {video.name if video else 'MISSING'}")


if __name__ == "__main__":
    main()
