import argparse
import sys
import tempfile
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from generateScoreFromAudioFile import buildScoreFromAudioFile

AUDIO_FILENAME = "bach-prelude-c-major-156935.mp3"
TEMPO = 64          # the detected tempo is double this, which would put every barline in the wrong place
SKIPPED_BAR = 26    # this recording leaves out bar 26 of the piece

# the accuracy when this test was written, rounded down. Raise these as the transcription improves
MINIMUM_FOUND = 0.864       # share of the notes in the piece which are in the score
MINIMUM_CORRECT = 0.889     # share of the notes in the score which are in the piece

SEMITONES = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
NOTE_NAMES = ('C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B')

# Bach, Prelude in C major, BWV 846. Bars 1 to 32 each have 5 notes, played 1 2 3 4 5 3 4 5, twice
PATTERN_BARS = (
    "C4 E4 G4 C5 E5",       # 1
    "C4 D4 A4 D5 F5",
    "B3 D4 G4 D5 F5",
    "C4 E4 G4 C5 E5",
    "C4 E4 A4 E5 A5",       # 5
    "C4 D4 F#4 A4 D5",
    "B3 D4 G4 D5 G5",
    "B3 C4 E4 G4 C5",
    "A3 C4 E4 G4 C5",
    "D3 A3 D4 F#4 C5",      # 10
    "G3 B3 D4 G4 B4",
    "G3 Bb3 E4 G4 C#5",
    "F3 A3 D4 A4 D5",
    "F3 Ab3 D4 F4 B4",
    "E3 G3 C4 G4 C5",       # 15
    "E3 F3 A3 C4 F4",
    "D3 F3 A3 C4 F4",
    "G2 D3 G3 B3 F4",
    "C3 E3 G3 C4 E4",
    "C3 G3 Bb3 C4 E4",      # 20
    "F2 F3 A3 C4 E4",
    "F#2 C3 A3 C4 Eb4",
    "Ab2 F3 B3 C4 D4",
    "G2 F3 G3 B3 D4",
    "G2 E3 G3 C4 E4",       # 25
    "G2 D3 G3 C4 F4",
    "G2 D3 G3 B3 F4",
    "G2 Eb3 A3 C4 F#4",
    "G2 E3 G3 C4 G4",
    "G2 D3 G3 C4 F4",       # 30
    "G2 D3 G3 B3 F4",
    "C2 C3 G3 Bb3 E4",
)
PATTERN_ORDER = (0, 1, 2, 3, 4, 2, 3, 4) * 2

# the ending, with a space between sixteenths and a + between notes played together
ENDING_BARS = (
    "C2 C3 F3 A3 C4 F4 C4 A3 C4 A3 F3 A3 F3 D3 F3 D3",      # 33
    "C2 B2 G4 B4 D5 F5 D5 B4 D5 B4 G4 B4 D4 F4 E4 D4",
    "C2+C3+E4+G4+C5",                                       # 35
)

def getMidiValue(step, alter, octave):
    return 12 * (octave + 1) + SEMITONES[step] + alter

def getMidiValueFromName(name):
    alter = name.count('#') - name.count('b')
    return getMidiValue(name[0], alter, int(name[-1]))

def getNoteName(midiValue):
    return f"{NOTE_NAMES[midiValue % 12]}{midiValue // 12 - 1}"

def createAnswerKey():
    # a set of (measure in the score, quarter notes into the measure, MIDI value), one for each note played
    bars = []
    for pattern in PATTERN_BARS:
        names = pattern.split()
        bars.append([names[index] for index in PATTERN_ORDER])
    bars += [bar.split() for bar in ENDING_BARS]
    del bars[SKIPPED_BAR - 1]

    return {
        (measure, Fraction(sixteenth, 4), getMidiValueFromName(name))
        for measure, bar in enumerate(bars, start=1)
        for sixteenth, names in enumerate(bar)
        for name in names.split('+')}

def readNotesFromXml(xmlPath):
    # the same as the answer key, read from a MusicXML file
    root = ET.parse(xmlPath).getroot()
    if root.tag != 'score-partwise':
        raise ValueError("not a MusicXML score")

    notes = set()
    for part in root.iter('part'):
        divisions = 1
        for measureNumber, measure in enumerate(part.iter('measure'), start=1):
            position = chordPosition = Fraction(0)
            for element in measure:
                if element.tag == 'attributes':
                    divisions = int(element.findtext('divisions', str(divisions)))
                elif element.tag == 'backup':
                    position -= Fraction(int(element.findtext('duration')), divisions)
                elif element.tag == 'forward':
                    position += Fraction(int(element.findtext('duration')), divisions)
                elif element.tag == 'note':
                    # every note of a chord after the first starts where the first one did
                    if element.find('chord') is None:
                        chordPosition = position
                        position += Fraction(int(element.findtext('duration', '0')), divisions)

                    # a note tied to an earlier one isn't played again
                    isTiedOver = any(tie.get('type') == 'stop' for tie in element.findall('tie'))
                    pitch = element.find('pitch')
                    if pitch is None or isTiedOver:
                        continue

                    midiValue = getMidiValue(
                        pitch.findtext('step'),
                        int(float(pitch.findtext('alter', '0'))),
                        int(pitch.findtext('octave')))
                    notes.add((measureNumber, chordPosition, midiValue))

    return notes

def describeNotes(notes):
    # for example 4:D5 is a D5 on the 4th sixteenth of the bar
    descriptions = []
    for _, position, midiValue in sorted(notes):
        sixteenth = float(4 * position + 1)
        descriptions.append(f"{sixteenth:g}:{getNoteName(midiValue)}")

    return " ".join(descriptions) or "-"

def printMistakes(answerKey, scoreNotes):
    print("Mistakes, as sixteenth:note. Bars are numbered as in the score")
    for measure in sorted({note[0] for note in answerKey | scoreNotes}):
        expected = {note for note in answerKey if note[0] == measure}
        written = {note for note in scoreNotes if note[0] == measure}
        if expected == written:
            continue

        print(f"  bar {measure}: found {len(expected & written)} of {len(expected)}")
        print(f"    missing: {describeNotes(expected - written)}")
        print(f"    wrong:   {describeNotes(written - expected)}")
    print()

def checkAccuracy(xmlPath):
    # a note is only right if it has the right pitch, in the right bar, at the right position in the bar.
    # Note lengths aren't checked
    answerKey = createAnswerKey()
    scoreNotes = readNotesFromXml(xmlPath)
    rightCount = len(answerKey & scoreNotes)

    found = rightCount / len(answerKey)
    correct = rightCount / len(scoreNotes) if scoreNotes else 0.0
    passed = found >= MINIMUM_FOUND and correct >= MINIMUM_CORRECT

    printMistakes(answerKey, scoreNotes)
    print(f"found:   {found:6.1%}  ({rightCount} of the {len(answerKey)} notes in the piece), minimum {MINIMUM_FOUND:.1%}")
    print(f"correct: {correct:6.1%}  ({rightCount} of the {len(scoreNotes)} notes in the score), minimum {MINIMUM_CORRECT:.1%}")

    # positions only line up with the piece at the right tempo
    tempoMark = ET.parse(xmlPath).getroot().findtext('.//per-minute')
    if tempoMark != str(TEMPO):
        print(f"WARNING: the score's tempo is {tempoMark}. The bars only match the piece with --tempo {TEMPO}")

    print("PASSED" if passed else "FAILED")

    return passed

if __name__ == '__main__':
    testDir = Path(__file__).resolve().parent
    resultsDir = testDir / "results"

    parser = argparse.ArgumentParser(description="Check a score of the Bach prelude against the notes of the piece.")
    parser.add_argument(
        "filename",
        nargs="?",
        type=Path,
        help=f"path to a MusicXML file made with --tempo {TEMPO}, or the name of a file in src/tests/results "
             "(default: generate one from the audio, without changing the results folder)")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tempDir:
        if args.filename is None:
            print(f"Generating a score of {AUDIO_FILENAME} at {TEMPO} BPM...")
            xmlPath = Path(tempDir) / "accuracy.xml"
            buildScoreFromAudioFile(testDir / "audio" / AUDIO_FILENAME, TEMPO).export_xml(xmlPath)
        else:
            # use the path as given, otherwise look for it in the results folder
            xmlPath = args.filename if args.filename.is_file() else resultsDir / args.filename
            if not xmlPath.is_file():
                parser.error(f"XML file not found: {args.filename}")

        try:
            passed = checkAccuracy(xmlPath)
        except (ValueError, ET.ParseError) as error:
            parser.error(f"could not read {xmlPath}: {error}")

    sys.exit(0 if passed else 1)
