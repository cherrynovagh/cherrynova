#!/usr/bin/env python3
"""
Step 1: Extract the officer's narrative from each crash report PDF.

Each crash report downloaded from CARE (Batch export) is a PDF. The officer's
written description of the crash appears under the heading "NARRATIVE". This
script converts each PDF to text, finds the narrative section, cleans it, and
saves all narratives in one JSON file that Step 2 (run_rideshare.py) reads.

Requirements:
    - Python 3
    - pdftotext (part of the Poppler tools)

Usage:
    python3 extract_narratives.py <folder_with_pdfs> <output_file.json>

Example:
    python3 extract_narratives.py "Police Narratives" rows.json

Output (one entry per crash report):
    {"order": 1, "case": "<crash number>", "narrative": "<narrative text>"}

Note: narratives contain personal information (names, addresses).
Keep the output file private and do not upload it to GitHub.
"""
import glob
import json
import os
import re
import subprocess
import sys

# The narrative ends where the next section of the crash report begins.
NEXT_SECTIONS = r"ROADWAY ENVIRONMENT|WITNESS|PERSON|OCCUPANT|VEHICLE|DIAGRAM"

# Text between a line starting with "NARRATIVE" and the next section heading
# (or the end of the document).
NARRATIVE_PATTERN = re.compile(
    r"\n\s*NARRATIVE[^\n]*\n(.*?)(?=\n\s*(" + NEXT_SECTIONS + r")\b|\Z)",
    re.S,
)


def pdf_to_text(pdf_path):
    """Convert one PDF to plain text, keeping the page layout."""
    result = subprocess.run(["pdftotext", "-layout", pdf_path, "-"],
                            capture_output=True, text=True)
    return result.stdout


def extract_narrative(text):
    """Return the narrative section(s) of a crash report as clean text."""
    # A report can have more than one narrative section (e.g., a continuation
    # page); keep them all, separated by a blank line.
    sections = []
    for match in NARRATIVE_PATTERN.finditer(text):
        section = re.sub(r"[ \t]+", " ", match.group(1))  # collapse extra spaces
        sections.append(section.strip())
    narrative = "\n\n".join(sections)

    # Remove leftover "NARRATIVE" heading lines and invisible control characters.
    narrative = re.sub(r"\n\s*NARRATIVE\s*(?=\n|$)", "", narrative)
    narrative = re.sub(r"[\x00-\x08\x0b-\x1f]", "", narrative)
    return narrative.strip()


def main():
    if len(sys.argv) != 3:
        sys.exit("Usage: python3 extract_narratives.py <folder_with_pdfs> <output_file.json>")
    pdf_folder, output_file = sys.argv[1], sys.argv[2]

    pdf_files = sorted(glob.glob(os.path.join(pdf_folder, "*.pdf")))
    rows = []
    for order, pdf_path in enumerate(pdf_files, start=1):
        crash_number = os.path.basename(pdf_path)[:-4]  # file name without ".pdf"
        narrative = extract_narrative(pdf_to_text(pdf_path))
        rows.append({"order": order, "case": crash_number, "narrative": narrative})

    with open(output_file, "w") as f:
        json.dump(rows, f, indent=0)
    print(f"{len(rows)} narratives saved to {output_file}")


if __name__ == "__main__":
    main()
