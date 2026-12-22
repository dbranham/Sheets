import argparse
import sys
import tempfile
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from generateScoreFromAudioFile import buildScoreFromAudioFile

# each MusicXML file in answerKeys holds the notes played in the recording of the same name, written at the
# tempo detected from it, as scores are generated without giving one. The Bach prelude is detected at double its
# speed, so its key has eighth notes where the piece has sixteenths

# the current accuracy of each recording, rounded down. Raise these as the transcription improves:
#   found:     share of the notes in the answer key which are in the score
#   correct:   share of the notes in the score which are in the answer key
#   durations: share of the matched chords which last as long as in the answer key, except the final chord
MINIMUMS = {
    "bach-prelude-c-major-156935": {"found": 0.941, "correct": 0.958, "durations": 0.972},
    "Reference Scales_On C": {"found": 1.0, "correct": 1.0, "durations": 0.980},
    "low-neighboring-notes": {"found": 0.894, "correct": 0.790, "durations": 1.0},
    "octave-over-held-note": {"found": 1.0, "correct": 1.0, "durations": 1.0},
    "octaves-together": {"found": 0.619, "correct": 1.0, "durations": 1.0},
    "quiet-notes": {"found": 1.0, "correct": 1.0, "durations": 1.0},
    "repeated-notes": {"found": 0.922, "correct": 1.0, "durations": 1.0},
    "ritardando": {"found": 1.0, "correct": 1.0, "durations": 1.0},
    "triplets": {"found": 1.0, "correct": 1.0, "durations": 1.0},
    "single-keys": {"found": 0.795, "correct": 0.551, "durations": 1.0},
    "octave-pairs": {"found": 0.480, "correct": 0.784, "durations": 1.0},
}

SEMITONES = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
NOTE_NAMES = ('C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B')

def getMidiValue(step, alter, octave):
    return 12 * (octave + 1) + SEMITONES[step] + alter

def getNoteName(midiValue):
    return f"{NOTE_NAMES[midiValue % 12]}{midiValue // 12 - 1}"

# the names of note lengths, in quarter notes, longest first
NOTE_VALUES = (("whole", Fraction(4)), ("half", Fraction(2)), ("quarter", Fraction(1)), ("eighth", Fraction(1, 2)),
               ("16th", Fraction(1, 4)), ("32nd", Fraction(1, 8)))
NOTE_LENGTHS = sorted(
    [(length * factor, prefix + name)
     for name, length in NOTE_VALUES
     for prefix, factor in (("", 1), ("dotted ", Fraction(3, 2)), ("triplet ", Fraction(2, 3)))],
    reverse=True)

def getLengthName(duration):
    # for example "dotted quarter", or "half+eighth" for a length which needs tied notes
    names = []
    remaining = duration
    while remaining > 0:
        match = next(((length, name) for length, name in NOTE_LENGTHS if length <= remaining), None)
        if match is None:
            return f"{float(duration):g} quarter notes"

        # a single note of exactly this length is the simplest name for it
        exact = next((name for length, name in NOTE_LENGTHS if length == remaining), None)
        if exact:
            names.append(exact)
            break

        # otherwise start with the longest plain note which fits
        length, name = next(((value, name) for name, value in NOTE_VALUES if value <= remaining), match)
        names.append(name)
        remaining -= length

    return "+".join(names)

def readScore(xmlPath):
    # Returns the tempo, and a list of (start, duration, MIDI values, bar, position in the bar), one for each
    # moment at which notes are played. Times are in quarter notes, and a duration lasts until the next
    # moment, so a score which holds notes in separate voices compares with one which doesn't
    root = ET.parse(xmlPath).getroot()
    if root.tag != 'score-partwise':
        raise ValueError("not a MusicXML score")

    onsets = {}     # start: (MIDI values, bar, position in the bar)
    end = Fraction(0)
    for part in root.iter('part'):
        divisions = 1
        measureStart = Fraction(0)
        for measureNumber, measure in enumerate(part.iter('measure'), start=1):
            position = chordPosition = length = Fraction(0)
            for element in measure:
                # the measure is as long as the furthest point reached in it, including by rests
                length = max(length, position)
                if element.tag == 'attributes':
                    divisions = int(element.findtext('divisions', str(divisions)))
                elif element.tag == 'backup':
                    position -= Fraction(int(element.findtext('duration')), divisions)
                elif element.tag == 'forward':
                    position += Fraction(int(element.findtext('duration')), divisions)
                elif element.tag == 'note':
                    # every note of a chord after the first starts where the first one did
                    duration = Fraction(int(element.findtext('duration', '0')), divisions)
                    if element.find('chord') is None:
                        chordPosition = position
                        position += duration

                    pitch = element.find('pitch')
                    if pitch is None:
                        continue

                    end = max(end, measureStart + chordPosition + duration)

                    # a note tied to an earlier one isn't played again
                    if any(tie.get('type') == 'stop' for tie in element.findall('tie')):
                        continue

                    midiValue = getMidiValue(
                        pitch.findtext('step'),
                        int(float(pitch.findtext('alter', '0'))),
                        int(pitch.findtext('octave')))
                    onset = onsets.setdefault(measureStart + chordPosition, (set(), measureNumber, chordPosition))
                    onset[0].add(midiValue)

            measureStart += max(length, position)

    starts = sorted(onsets)
    chords = [
        (start, nextStart - start, *onsets[start])
        for start, nextStart in zip(starts, starts[1:] + [end])]

    return root.findtext('.//per-minute'), chords

def alignChords(keyChords, scoreChords):
    # Match the two sequences of chords in order, as a text diff matches lines, so that a chord which is
    # too long or too short doesn't put all the later ones out of place. A chord can be left unmatched,
    # for example the second of two sixteenths which were written as one eighth.
    # Returns a list of (key chord, score chord), where one of them is None if it was left unmatched.
    # The best match has the most notes in common, then the most equal durations, then the fewest unmatched
    def pairValue(keyChord, scoreChord):
        sharedCount = len(keyChord[2] & scoreChord[2])
        sameDuration = sharedCount > 0 and keyChord[1] == scoreChord[1]
        return sharedCount * 100_000_000 + sameDuration * 10_000

    # best[i][j] is the value of the best match of the first i key chords and the first j score chords
    best = [[-j for j in range(len(scoreChords) + 1)]]
    for i, keyChord in enumerate(keyChords, start=1):
        row = [-i]
        for j, scoreChord in enumerate(scoreChords, start=1):
            row.append(max(
                best[i - 1][j - 1] + pairValue(keyChord, scoreChord),
                best[i - 1][j] - 1,
                row[j - 1] - 1))
        best.append(row)

    # walk back from the end to find which chords were matched
    pairs = []
    i, j = len(keyChords), len(scoreChords)
    while i > 0 or j > 0:
        if i > 0 and j > 0 and best[i][j] == best[i - 1][j - 1] + pairValue(keyChords[i - 1], scoreChords[j - 1]):
            i, j = i - 1, j - 1
            pairs.append((keyChords[i], scoreChords[j]))
        elif i > 0 and best[i][j] == best[i - 1][j] - 1:
            i -= 1
            pairs.append((keyChords[i], None))
        else:
            j -= 1
            pairs.append((None, scoreChords[j]))

    return pairs[::-1]

def describeNotes(position, midiValues):
    # for example 4:D5 is a D5 on the 4th sixteenth of the bar
    return [f"{float(4 * position + 1):g}:{getNoteName(midiValue)}" for midiValue in sorted(midiValues)]

def printMistakes(pairs, finalChord):
    bars = {}       # bar: (missing, wrong, wrong durations)
    bar, position = 1, Fraction(0)
    for keyChord, scoreChord in pairs:
        # an unmatched score chord is listed at the position of the key chord before it
        if keyChord is not None:
            _, duration, midiValues, bar, position = keyChord
        missing, wrong, wrongDurations = bars.setdefault(bar, ([], [], []))

        if scoreChord is None:
            missing += describeNotes(position, midiValues)
        elif keyChord is None:
            wrong += describeNotes(position, scoreChord[2])
        else:
            missing += describeNotes(position, midiValues - scoreChord[2])
            wrong += describeNotes(position, scoreChord[2] - midiValues)
            if keyChord is not finalChord and midiValues & scoreChord[2] and duration != scoreChord[1]:
                wrongDurations.append(
                    f"{float(4 * position + 1):g}:{getLengthName(scoreChord[1])} (not {getLengthName(duration)})")

    print("Mistakes, as sixteenth:note. Bars and positions are those of the answer key.")
    print("A duration of 3:eighth (not 16th) is a chord on the 3rd sixteenth, written as an eighth")
    for bar, mistakes in sorted(bars.items()):
        if not any(mistakes):
            continue

        print(f"  bar {bar}:")
        for label, descriptions in zip(("missing:", "wrong:", "duration:"), mistakes):
            if descriptions:
                # durations have spaces in them, so they need something else between them
                separator = ", " if label == "duration:" else " "
                print(f"    {label:9} {separator.join(descriptions)}")
    print()

def checkAccuracy(xmlPath, keyPath, verbose=False):
    # a note is only right if it has the right pitch, in a chord matched to the one holding it in the answer key
    keyTempo, keyChords = readScore(keyPath)
    scoreTempo, scoreChords = readScore(xmlPath)
    pairs = alignChords(keyChords, scoreChords)
    matched = [(key, score) for key, score in pairs if key and score and key[2] & score[2]]

    keyCount = sum(len(chord[2]) for chord in keyChords)
    scoreCount = sum(len(chord[2]) for chord in scoreChords)
    rightCount = sum(len(key[2] & score[2]) for key, score in matched)
    # the final chord's length isn't checked, as it depends on how long the recording lets it fade
    finalChord = keyChords[-1]
    timed = [(key, score) for key, score in matched if key is not finalChord]
    durationCount = sum(key[1] == score[1] for key, score in timed)
    chordCount = sum(key[2] == score[2] for key, score in matched)

    results = {
        "found": (rightCount, keyCount, "notes in the answer key"),
        "correct": (rightCount, scoreCount, "notes in the score"),
        "durations": (durationCount, len(timed), "matched chords before the final one"),
    }
    minimums = MINIMUMS.get(keyPath.stem, {})

    if verbose:
        printMistakes(pairs, finalChord)
    passed = True
    for name, (count, total, description) in results.items():
        share = count / total if total else 0.0
        minimum = minimums.get(name, 0.0)
        passed = passed and share >= minimum
        print(f"{name + ':':11}{share:6.1%}  ({count} of the {total} {description}), minimum {minimum:.1%}")
    print(f"chords with exactly the right notes: {chordCount} of {len(keyChords)}")

    # note lengths only compare at the same tempo
    if scoreTempo != keyTempo:
        print(f"WARNING: the score's tempo is {scoreTempo}, and the answer key's is {keyTempo}. "
              "Durations only compare at the same tempo")

    print("PASSED" if passed else "FAILED")

    return passed

if __name__ == '__main__':
    testDir = Path(__file__).resolve().parent
    resultsDir = testDir / "results"
    keyPaths = sorted((testDir / "answerKeys").glob("*.xml"))

    parser = argparse.ArgumentParser(description="Check generated scores against the answer keys.")
    parser.add_argument(
        "filename",
        nargs="?",
        type=Path,
        help="path to a MusicXML file, or the name of a file in src/tests/results, "
             "named after its recording (default: generate one from each recording which has an answer key, "
             "without changing the results folder)")
    parser.add_argument("-v", "--verbose", action="store_true", help="list the mistakes in each bar")
    args = parser.parse_args()

    xmlPath = None
    if args.filename is not None:
        # use the path as given, otherwise look for it in the results folder
        xmlPath = args.filename if args.filename.is_file() else resultsDir / args.filename
        if not xmlPath.is_file():
            parser.error(f"XML file not found: {args.filename}")

        keyPaths = [keyPath for keyPath in keyPaths if keyPath.stem == xmlPath.stem]
        if not keyPaths:
            parser.error(f"no answer key named {xmlPath.stem}.xml")

    passed = bool(keyPaths)
    with tempfile.TemporaryDirectory() as tempDir:
        for keyPath in keyPaths:
            try:
                scorePath = xmlPath
                if scorePath is None:
                    audioPath = next((testDir / "audio").glob(f"{keyPath.stem}.*"), None)
                    if audioPath is None:
                        print(f"SKIPPED {keyPath.name}: there's no recording of the same name in the audio folder yet")
                        continue

                    print(f"Generating a score of {audioPath.name}...")
                    scorePath = Path(tempDir) / keyPath.name
                    buildScoreFromAudioFile(audioPath).export_xml(scorePath)

                passed = checkAccuracy(scorePath, keyPath, args.verbose) and passed
            except (ValueError, ET.ParseError) as error:
                parser.error(f"could not read the score or answer key: {error}")

    sys.exit(0 if passed else 1)
