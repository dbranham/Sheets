import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import verovio

RENDER_OPTIONS = {
    'inputFrom': 'xml',         # MusicXML, otherwise verovio guesses the format from the content
    'pageHeight': 60000,        # tallest page allowed, so that a score fits in one image
    'adjustPageHeight': True,   # trim the page to the height of the music
    'breaks': 'auto',
    'footer': 'none',
}

def convertScoreToSvg(xmlPath):
    xmlText = xmlPath.read_text(encoding='utf-8-sig')

    # verovio renders empty or damaged files without complaint, so check the file first
    root = ET.fromstring(xmlText)
    if root.tag != 'score-partwise':
        raise ValueError("not a MusicXML score")

    # musicscore puts a beam on every note of a chord, verovio drops notes unless it is only on the first
    for note in root.iter('note'):
        if note.find('chord') is not None:
            for beam in note.findall('beam'):
                note.remove(beam)

    toolkit = verovio.toolkit()
    toolkit.setOptions(RENDER_OPTIONS)

    if not toolkit.loadData(ET.tostring(root, encoding='unicode')):
        raise ValueError("verovio could not read the score")

    svgPages = [toolkit.renderToSVG(page) for page in range(1, toolkit.getPageCount() + 1)]

    # verovio can lose notes without failing, so compare the note counts before saving anything
    expectedNotes = sum(note.find('rest') is None for note in root.iter('note'))
    renderedNotes = sum(svg.count('class="note"') for svg in svgPages)
    if renderedNotes != expectedNotes:
        raise ValueError(f"verovio rendered {renderedNotes} of {expectedNotes} notes")

    svgPaths = []
    for page, svg in enumerate(svgPages, start=1):
        # verovio's background is transparent, which hides the black notes in dark image viewers
        rootTagEnd = svg.index('>', svg.index('<svg')) + 1
        svg = svg[:rootTagEnd] + '<rect width="100%" height="100%" fill="white"/>' + svg[rootTagEnd:]

        # only very long scores need more than one page
        suffix = f"-page{page}" if page > 1 else ""
        svgPath = xmlPath.with_name(f"{xmlPath.stem}{suffix}.svg")
        svgPath.write_text(svg, encoding='utf-8')
        svgPaths.append(svgPath)

    return svgPaths

if __name__ == '__main__':
    resultsDir = Path(__file__).resolve().parent / "tests" / "results"

    parser = argparse.ArgumentParser(description="Convert MusicXML scores to SVG sheet music.")
    parser.add_argument(
        "filenames",
        nargs="*",
        type=Path,
        help="paths to MusicXML files, or names of files in src/tests/results (default: every .xml file in that folder)")
    args = parser.parse_args()

    filenames = args.filenames or sorted(resultsDir.glob("*.xml"))
    if not filenames:
        parser.error(f"no .xml files found in {resultsDir}")

    failed = False
    for filename in filenames:
        # use the path as given, otherwise look for it in the results folder
        xmlPath = filename if filename.is_file() else resultsDir / filename

        try:
            for svgPath in convertScoreToSvg(xmlPath):
                print(f"created {svgPath}")
        except (OSError, ValueError, ET.ParseError) as error:
            print(f"could not convert {filename}: {error}", file=sys.stderr)
            failed = True

    sys.exit(1 if failed else 0)
