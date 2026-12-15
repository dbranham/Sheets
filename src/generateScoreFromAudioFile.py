import argparse
import librosa
import numpy as np
from pathlib import Path
from fractions import Fraction

from musicscore.beat import Beat
from musicscore.chord import Chord
from musicscore.measure import Measure
from musicscore.part import Part
from musicscore.score import Score
from musicscore.staff import Staff
from musicscore.voice import Voice

def findSubdivision(onsetFrames, quarterNoteFrames):
    # number of equal parts to divide a quarter note into, so that the shortest common note fits
    gaps = np.diff(onsetFrames)
    if len(gaps) == 0:
        return 1

    # start from a low percentile rather than the minimum, which could be a false onset,
    # then move to the average of the gaps that are similar to it
    shortestGap = np.percentile(gaps, 10)
    for _ in range(5):
        similarGaps = gaps[(gaps >= 0.75 * shortestGap) & (gaps <= 1.35 * shortestGap)]
        if len(similarGaps) == 0:
            break
        shortestGap = similarGaps.mean()

    # choose the closest by ratio: quarters, eighths, triplets, sixteenths, sextuplets or thirty-seconds
    return min((1, 2, 3, 4, 6, 8), key=lambda n: abs(np.log(quarterNoteFrames / shortestGap / n)))

def buildScoreFromAudioFile(filename):
    # Create score
    score = Score()
    part = score.add_child(Part('P1', name='Part 1'))
    # measure = part.add_child(Measure(number=1))
    # staff = measure.add_child(Staff(number=1))
    # voice = staff.add_child(Voice(number=1))

    # Load file
    y, sr = librosa.load(filename)

    # Probablistic YIN
    freqs, voiced_flag, voiced_probs = librosa.pyin(
        y=y, 
        fmin=librosa.note_to_hz('C2'),
        fmax=librosa.note_to_hz('C7'),
        sr=sr)
    
    times = librosa.times_like(freqs)
    tempo = librosa.feature.tempo(y=y, sr=sr)

    # get onset detecion times, append last frame
    onsetDetectionTimes = np.append(
        librosa.onset.onset_detect(
            y=y, 
            sr=sr, 
            units='frames'), 
        len(freqs) - 1)
    
    # loudness of each frame, anything 40 dB below the loudest frame is silence
    # the fixed minimum is for recordings that contain only background noise
    rms = librosa.feature.rms(y=y)[0]
    silenceThreshold = max(0.01 * rms.max(), 0.0005)

    # Harmonic content extraction
    y_harmonic, y_percussive = librosa.effects.hpss(y)

    # use Constant Q Transform to calculate Pitch Class Profile (PCP), normalized
    chromagram = librosa.feature.chroma_cqt(
        y=y_harmonic, 
        sr=sr, 
        n_octaves=7)

    quarterNoteInSeconds = 60.0 / float(tempo[0])
    quarterNoteFrames = np.round(quarterNoteInSeconds / times[1])
    subdivision = findSubdivision(onsetDetectionTimes[:-1], quarterNoteFrames)
    currentNoteFrames = 0
    currentChord = [0] * 12
    onsetDetectionTimesFrameCounter = 0
    hasMusicStarted = False

    # loop through each frame
    for i in range(0, len(freqs)):
        currentNoteFrames += 1

        # loop through each note in chromagram at frame i, generate running total of intensity for each note
        for j in range(0, 12):
            currentChord[j] += chromagram[j][i]

        # if current frame equals next onset frame, add chord to score
        if i == onsetDetectionTimes[onsetDetectionTimesFrameCounter]:
            noteDurationFloat = float(currentNoteFrames) / quarterNoteFrames

            # round to the nearest subdivision, with halves rounding up. Every note lasts at least
            # one subdivision, only the gap before the first onset can round down to nothing
            isBeforeFirstOnset = onsetDetectionTimesFrameCounter == 0 and len(onsetDetectionTimes) > 1
            minimumUnits = 0 if isBeforeFirstOnset else 1
            noteDurationUnits = max(minimumUnits, int(noteDurationFloat * subdivision + 0.5))
            noteDurationRational = Fraction(noteDurationUnits, subdivision)

            if noteDurationRational != 0:
                midiValues = []

                # use the loudest frame in the first half of the segment, as the end contains the next note's attack
                # skip the first 2 frames, as the rms window still overlaps the previous sound there
                segmentStart = i - currentNoteFrames + 1
                halfLength = max(1, currentNoteFrames // 2)
                loudnessStart = segmentStart + min(2, halfLength - 1)
                segmentLoudness = rms[loudnessStart:segmentStart + halfLength].max()

                isSilent = segmentLoudness <= silenceThreshold
                hasMusicStarted = hasMusicStarted or not isSilent

                if not isSilent:
                    # normalize values in currentChord list, then add then to chord if value is above a threshold
                    for note in range(0, 12):
                        normalizedNoteIntensity = currentChord[note] / currentNoteFrames
                        if normalizedNoteIntensity > 0.3:
                            midiValues.append(60 + note)

                # add rest instead of a chord if silent or no notes in chord
                if len(midiValues) == 0: 
                    midiValues.append(0)

                # leave out leading silence, so the score begins with the first sound. The audio itself
                # isn't trimmed, as that would change the detected onsets and tempo
                # TODO: look into downbeat detection. The first sound is assumed to be beat 1, which puts
                # the barlines in the wrong place for pieces that start with a pickup or an intentional rest
                if hasMusicStarted:
                    part.add_chord(Chord(midiValues, noteDurationRational))

            # next onset frame
            onsetDetectionTimesFrameCounter += 1
            currentNoteFrames = 0
            currentChord = [0] * 12

    return score

if __name__ == '__main__':
    testsDir = Path(__file__).resolve().parent / "tests"
    audioDir = testsDir / "audio"

    parser = argparse.ArgumentParser(description="Generate a MusicXML score from an audio file.")
    parser.add_argument(
        "filename",
        nargs="?",
        type=Path,
        default=audioDir / "Reference Scales_On C.mp3",
        help="path to an audio file, or the name of a file in src/tests/audio (default: Reference Scales_On C.mp3)")
    args = parser.parse_args()

    # use the path as given, otherwise look for it in the test audio folder
    filePath = args.filename if args.filename.is_file() else audioDir / args.filename
    if not filePath.is_file():
        parser.error(f"audio file not found: {args.filename}")

    score = buildScoreFromAudioFile(filePath)

    xml_path = (testsDir / "results" / filePath.name).with_suffix('.xml')
    score.export_xml(xml_path)
    
