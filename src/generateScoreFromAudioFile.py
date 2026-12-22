import argparse
import librosa
import numpy as np
from pathlib import Path
from fractions import Fraction
from scipy.optimize import nnls

from musicscore.beat import Beat
from musicscore.chord import Chord
from musicscore.measure import Measure
from musicscore.metronome import Metronome
from musicscore.part import Part
from musicscore.score import Score
from musicscore.staff import Staff
from musicscore.voice import Voice

LOWEST_MIDI_VALUE = 21  # A0
SEMITONE_COUNT = 88     # standard piano, A0 through C8
MIDDLE_C = 60           # the lowest note written in the treble clef, lower ones are in the bass clef

def findShortestGap(gaps):
    # start from a low percentile rather than the minimum, which could be a false onset,
    # then move to the average of the gaps that are similar to it
    shortestGap = np.percentile(gaps, 10)
    for _ in range(5):
        similarGaps = gaps[(gaps >= 0.75 * shortestGap) & (gaps <= 1.35 * shortestGap)]
        if len(similarGaps) == 0:
            break
        shortestGap = similarGaps.mean()

    return shortestGap

def findOnsets(y, sr):
    onsetEnvelope = librosa.onset.onset_strength(y=y, sr=sr)
    onsets = librosa.onset.onset_detect(onset_envelope=onsetEnvelope, sr=sr, units='frames')
    gaps = np.diff(onsets)
    if len(gaps) == 0:
        return onsets

    # only look for quiet notes if there's a steady pulse: most gaps are the length of the shortest note
    shortestGap = findShortestGap(gaps)
    if np.mean((gaps >= 0.75 * shortestGap) & (gaps <= 1.35 * shortestGap)) < 0.65:
        return onsets

    # librosa's threshold is relative to the loudest attack in the recording, so it misses quiet notes.
    # Accept a weaker peak (delta is 0.07 by default) if it's on the pulse between the notes on either side,
    # and isn't in near silence (20 dB below the loudest frame), where weak peaks are notes being released.
    loudness = librosa.feature.rms(y=y)[0]
    quietOnsets = []
    weakerPeaks = librosa.onset.onset_detect(onset_envelope=onsetEnvelope, sr=sr, units='frames', delta=0.03)
    for peak in np.setdiff1d(weakerPeaks, onsets):
        after = np.searchsorted(onsets, peak)
        if 0 < after < len(onsets):
            steps = np.array([peak - onsets[after - 1], onsets[after] - peak]) / shortestGap
            isOnPulse = steps.min() >= 0.75 and np.all(np.abs(steps - np.round(steps)) <= 0.15)
            if isOnPulse and loudness[peak + 2:peak + 6].max(initial=0) >= 0.1 * loudness.max():
                quietOnsets.append(peak)

    return np.union1d(onsets, quietOnsets).astype(int)

def createNoteTemplates():
    # column n is what the CQT shows when only semitone n is played: the note and its harmonics, with the leakage
    # of each into the neighboring semitones (from the CQT's Hann window). Harmonic h is weighted 1/h^1.5, which is
    # an amplitude of 1/h, times the 1/sqrt(h) that librosa.cqt scales higher frequencies by
    binFrequencies = 2.0 ** (np.arange(SEMITONE_COUNT) / 12)    # relative to A0
    qualityFactor = (2 ** (2 / 12) + 1) / (2 ** (2 / 12) - 1)   # cycles in each CQT window, about 17.3
    templates = np.zeros((SEMITONE_COUNT, SEMITONE_COUNT))

    for harmonic in range(1, 9):
        offset = (np.outer(1 / binFrequencies, binFrequencies) * harmonic - 1) * qualityFactor
        # a Hann window is a constant plus a cosine, so its frequency response is the sum of 3 sincs
        hannResponse = np.sinc(offset) + 0.5 * np.sinc(offset - 1) + 0.5 * np.sinc(offset + 1)
        templates += harmonic ** -1.5 * np.abs(hannResponse)

    # square root, so that quiet notes aren't drowned out by loud ones
    templates = np.sqrt(templates)
    return templates / np.linalg.norm(templates, axis=0)

SUBDIVISIONS = (1, 2, 3, 4, 6, 8, 12)   # quarters, eighths, triplets, sixteenths, sextuplets, thirty-seconds...
SUBDIVISION_TOLERANCE = 0.25    # how far a note can be from a whole number of units, and still fit the grid
SUBDIVISION_MARGIN = 0.05       # a finer grid has to fit this much better, to be worth using

def findSubdivision(onsetFrames, quarterNoteFrames):
    # number of equal parts to divide a quarter note into, so that the notes fit the grid.
    # The grid has to suit every note: eighths followed by triplets need sextuplets, as an eighth is 3 of them
    # and a triplet is 2, while with triplets alone an eighth is 1.5 units and can't be written.
    gaps = np.diff(onsetFrames)
    if len(gaps) == 0:
        return 1

    # the share of notes whose length is close to a whole number of units, for each grid
    fits = []
    for subdivision in SUBDIVISIONS:
        units = gaps / (quarterNoteFrames / subdivision)
        fits.append(np.mean((units >= 0.8) & (np.abs(units - np.round(units)) <= SUBDIVISION_TOLERANCE)))

    # the coarsest grid which fits nearly as well as the best, as a finer grid can fit anything
    # (a note shorter than one unit never fits, a sixteenth is 0.75 of a triplet and shouldn't pass for one)
    return next(n for n, fit in zip(SUBDIVISIONS, fits) if fit >= max(fits) - SUBDIVISION_MARGIN)

TEMPO_ADAPTATION = 0.3      # how far the tempo moves towards each note's length
TEMPO_FIT = 0.3             # a note's length is clear if it's this close to a whole number of units
TEMPO_RANGE = (0.5, 3.0)    # the tempo can't drift further than this from the starting one, as a multiple of it
SAME_LENGTH_TOLERANCE = 0.25    # a note this close to the previous one's length is written the same
BEAT_GRIDS = (1, 2, 3, 4, 6)    # equal parts a single beat can be divided into, coarsest first
BEAT_TOLERANCE_FRAMES = 1.25    # onsets are measured in whole frames, so a note's length can be a frame out

# an onset this close to the start, about 0.1 seconds, is the attack of a recording which starts with its first note
FIRST_ATTACK_FRAMES = 4

def findBeatLengths(segmentFrames, beatRemaining, quarterNoteFrames):
    # Lengths, in quarter notes, of the notes which fill the rest of the current beat, on the coarsest grid where
    # all of them sit and the last one ends exactly on the next beat. None if there is no such grid.
    # A grid for each beat lets sixteenths and triplets be near each other. One grid fine enough for both would
    # have units of only a couple of frames, too small to measure.
    for grid in BEAT_GRIDS:
        lengths = []
        for frames in segmentFrames:
            ratio = frames * grid / quarterNoteFrames
            units = max(1, int(ratio + 0.5))
            if abs(ratio - units) * quarterNoteFrames / grid > BEAT_TOLERANCE_FRAMES:
                break

            lengths.append(Fraction(units, grid))
            if sum(lengths) >= beatRemaining:
                break

        if sum(lengths) == beatRemaining:
            return lengths

    return None

def findNoteDurations(onsetFrames, quarterNoteFrames, subdivision):
    # Duration of each segment in quarter notes, where segment n ends at onsetFrames[n] (inclusive).
    # The tempo of a performance is rarely constant, a piece can slow down at the end, and rounding each
    # note's length to the starting tempo would turn a ritardando into longer and longer notes.
    # Instead follow the tempo: notes are rounded at the current tempo, then the tempo moves towards how long
    # a quarter note appears to have been in them.
    # Notes are rounded a beat at a time where they fill one. Otherwise, a note is rounded on its own to the
    # subdivision which suits the whole recording.
    # Every note lasts at least one unit, only the first segment, the gap before the first onset, can last
    # nothing: it rounds down, or it's only the start of the first note's attack.
    segmentFrames = np.diff(onsetFrames, prepend=-1)
    firstDuration = Fraction(int(segmentFrames[0] * subdivision / quarterNoteFrames + 0.5), subdivision)
    if len(onsetFrames) == 1:
        return [max(Fraction(1, subdivision), firstDuration)]

    if onsetFrames[0] <= FIRST_ATTACK_FRAMES:
        firstDuration = Fraction(0)

    durations = [firstDuration]
    quarterFrames = quarterNoteFrames
    position = Fraction(0)      # quarter notes from the first onset, so beats are at whole numbers
    index = 1
    while index < len(segmentFrames):
        beatRemaining = int(position) + 1 - position
        lengths = findBeatLengths(segmentFrames[index:], beatRemaining, quarterFrames)
        isMeasured = lengths is not None    # whether the lengths say anything about the tempo
        if not isMeasured:
            ratio = segmentFrames[index] * subdivision / quarterFrames
            units = max(1, int(ratio + 0.5))

            # The grid already fits the notes, so a length between two whole numbers of units may be the
            # tempo changing, not an odd rhythm. If the previous note was one of those lengths, repeat it,
            # or the tempo would stop following a ritardando as soon as it fell a little behind.
            isClear = abs(ratio - units) <= TEMPO_FIT
            previousUnits = durations[-1] * subdivision if index > 1 else None
            isRepeated = not isClear and previousUnits in (int(ratio), int(ratio) + 1)
            if isRepeated:
                units = int(previousUnits)

            # A sudden change of tempo can leave a note nearer to a value on a fine grid than to the one it
            # has, such as 5 32nds for an eighth. Rhythms which differ are further apart than this.
            isAsLong = index > 1 and abs(segmentFrames[index] / segmentFrames[index - 1] - 1) <= SAME_LENGTH_TOLERANCE
            if isAsLong and previousUnits.denominator == 1:
                units = int(previousUnits)
                isClear = True

            lengths = [Fraction(units, subdivision)]
            isMeasured = isClear or isRepeated

        if isMeasured:
            frames = segmentFrames[index:index + len(lengths)].sum()
            quarterFrames += TEMPO_ADAPTATION * (frames / float(sum(lengths)) - quarterFrames)
            quarterFrames = min(max(quarterFrames, TEMPO_RANGE[0] * quarterNoteFrames),
                                TEMPO_RANGE[1] * quarterNoteFrames)

        durations += lengths
        position += sum(lengths)
        index += len(lengths)

    return durations

def findMidiValues(pitchClassStrengths, semitoneStrengths, noteTemplates):
    # The chromagram decides which of the 12 notes are playing, the semitones decide in which octaves.
    # The strongest semitone can't be used directly, as harmonics are often louder than the note itself,
    # so find the mix of note templates which best explains all of the semitone strengths.
    if semitoneStrengths.max() <= 0:
        return []

    relativeStrengths = semitoneStrengths / semitoneStrengths.max()
    noteAmounts, _ = nnls(noteTemplates, np.sqrt(relativeStrengths))
    noteAmounts /= noteAmounts.max()

    # a note needs some energy at its own pitch, otherwise it's only explaining another note's harmonics
    noteAmounts[relativeStrengths < 0.15] = 0

    midiValues = []
    for pitchClass in np.flatnonzero(pitchClassStrengths > 0.3):
        # the chromagram starts at C, but the semitones start at LOWEST_MIDI_VALUE
        lowestIndex = (pitchClass - LOWEST_MIDI_VALUE) % 12
        octaveAmounts = noteAmounts[lowestIndex::12]
        if octaveAmounts.max() <= 0.05:
            continue

        # more than one octave if they're about as strong as each other
        for octave in np.flatnonzero(octaveAmounts >= 0.9 * octaveAmounts.max()):
            midiValues.append(int(LOWEST_MIDI_VALUE + lowestIndex + 12 * octave))

    return sorted(midiValues)

# the level of each semitone before an onset is averaged over up to this many frames
LEVEL_FRAMES = 5
ATTACK_FRAMES_SKIPPED = 4   # frames after the previous onset which are left out of that average

def findStrengthsBefore(semitones, onset, previousOnset):
    # The level of each semitone before an onset. It's averaged, as low notes a semitone or so apart pulse while
    # they're held, and a single frame at the bottom of a pulse makes them seem to be played again.
    # The average doesn't reach back into the previous note's attack, which would hide a repeated note.
    start = max(onset - 1 - LEVEL_FRAMES, previousOnset + ATTACK_FRAMES_SKIPPED)
    start = max(0, min(start, onset - 2))       # at least 1 frame
    return semitones[:, start:max(1, onset - 1)].mean(axis=1)

def findStruckNotes(midiValues, strengthsBefore, strengthsAfter, noteTemplates):
    # which of the notes were played at this onset, rather than still sounding from an earlier one
    increases = np.maximum(strengthsAfter - strengthsBefore, 0)
    if len(midiValues) == 0 or increases.max() <= 0:
        return []

    relativeIncreases = increases / increases.max()
    noteIndexes = np.array(midiValues) - LOWEST_MIDI_VALUE
    harmonicOffsets = np.round(12 * np.log2(np.arange(1, 9))).astype(int)     # semitones above the note

    # 1. A played note gets louder at its own pitch. As another note's harmonics can make it louder too,
    # it also has to be a large part of the mix of notes which best explains the increase in sound.
    isLouder = (relativeIncreases >= 0.15) & (strengthsAfter >= 1.15 * strengthsBefore)
    noteAmounts, _ = nnls(noteTemplates, np.sqrt(relativeIncreases))

    # A note an octave above a held note is missed by findMidiValues, as it looks like the held note's harmonic.
    # If it's the main new sound, it was played, unless the lower note's 3rd or 5th harmonic also jumped.
    # Those can't come from the upper note, so they mean that the lower note was played again.
    newIndex = np.argmax(noteAmounts * isLouder)
    lowerIndex = newIndex - 12
    if isLouder[newIndex] and newIndex not in noteIndexes and lowerIndex in noteIndexes:
        oddBins = lowerIndex + harmonicOffsets[[2, 4]]
        oddBins = oddBins[oddBins < SEMITONE_COUNT]
        oddHasJumped = (relativeIncreases[oddBins] >= 0.1) & (strengthsAfter[oddBins] >= 2 * strengthsBefore[oddBins])
        if not oddHasJumped.any():
            noteIndexes = np.sort(np.append(noteIndexes, newIndex))
            midiValues = (noteIndexes + LOWEST_MIDI_VALUE).tolist()

    louderAmounts = (noteAmounts * isLouder)[noteIndexes]
    isStruck = (louderAmounts > 0) & (louderAmounts >= 0.3 * louderAmounts.max())

    # 2. A repeated note can get quieter at its own pitch, as it interferes with its earlier vibration,
    # but its octave harmonic still jumps. That only counts if no other played note explains the jump.
    explainedBins = noteIndexes[isStruck][:, None] + harmonicOffsets
    explainedBins = np.concatenate([explainedBins - 1, explainedBins, explainedBins + 1], axis=None)
    hasJumped = (relativeIncreases >= 0.2) & (strengthsAfter >= 5 * strengthsBefore)
    isInRange = (explainedBins >= 0) & (explainedBins < SEMITONE_COUNT)     # -1 would wrap around to C8
    hasJumped[explainedBins[isInRange]] = False
    for n, octaveIndex in enumerate(noteIndexes + 12):
        if octaveIndex < SEMITONE_COUNT and hasJumped[octaveIndex]:
            isStruck[n] = True

    # 3. If that finds nothing, look for a softly repeated note, where at least 2 of the first 6 harmonics double
    if not isStruck.any():
        hasDoubled = (relativeIncreases >= 0.1) & (strengthsAfter >= 2 * strengthsBefore)
        harmonicBins = [index + harmonicOffsets[:6] for index in noteIndexes]
        doubledCounts = np.array([hasDoubled[bins[bins < SEMITONE_COUNT]].sum() for bins in harmonicBins])
        if doubledCounts.max() >= 2:
            isStruck[doubledCounts.argmax()] = True

    return [midiValue for midiValue, struck in zip(midiValues, isStruck) if struck]

def createTempoMark(tempo):
    # show a whole number, as sheet music does
    tempoMark = Metronome(int(tempo + 0.5))

    # playback can be more exact, musicscore would give it the whole number too
    tempoMark.sound.tempo = round(float(tempo), 2)
    return tempoMark

def buildScoreFromAudioFile(filename, tempo=None):
    # tempo is in quarter notes per minute, and is detected from the audio if not given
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
    if tempo is None:
        tempo = float(librosa.feature.tempo(y=y, sr=sr)[0])
        # a detected tempo is always a whole number of frames per beat, so round off the floating point error
        quarterNoteFrames = np.round(60.0 / tempo / times[1])
    else:
        # not rounded, as that would turn 110 BPM into 112
        quarterNoteFrames = 60.0 / tempo / times[1]

    # get onset detecion times, append last frame
    onsetDetectionTimes = np.append(
        findOnsets(y, sr), 
        len(freqs) - 1)
    
    # loudness of each frame, anything 40 dB below the loudest frame is silence
    # the fixed minimum is for recordings that contain only background noise
    rms = librosa.feature.rms(y=y)[0]
    silenceThreshold = max(0.01 * rms.max(), 0.0005)

    # Harmonic content extraction
    y_harmonic, y_percussive = librosa.effects.hpss(y)

    # estimate how far the recording is from A440, in semitones. The chromagram can't do this itself,
    # as it has 3 bins per semitone and so mistakes 25 cents sharp for 8 cents flat
    tuning = librosa.estimate_tuning(y=y_harmonic, sr=sr, bins_per_octave=12)

    # use Constant Q Transform to calculate Pitch Class Profile (PCP), normalized
    chromagram = librosa.feature.chroma_cqt(
        y=y_harmonic, 
        sr=sr,
        tuning=3 * tuning,
        n_octaves=7)

    # use Constant Q Transform to calculate the strength of each semitone from A0 to C8
    semitones = np.abs(librosa.cqt(
        y=y_harmonic,
        sr=sr,
        fmin=librosa.midi_to_hz(LOWEST_MIDI_VALUE),
        n_bins=SEMITONE_COUNT,
        bins_per_octave=12,
        tuning=tuning))
    noteTemplates = createNoteTemplates()

    subdivision = findSubdivision(onsetDetectionTimes[:-1], quarterNoteFrames)
    hasMusicStarted = False
    scoreChords = []    # [MIDI values, duration], added to the score at the end as durations can grow

    # loop through each segment, from the frame after the previous onset up to and including the next onset
    segmentStart = 0
    onsetFrames = np.unique(onsetDetectionTimes)
    noteDurations = findNoteDurations(onsetFrames, quarterNoteFrames, subdivision)
    for segmentNumber, onsetFrame in enumerate(onsetFrames):
        currentNoteFrames = onsetFrame - segmentStart + 1

        # running total of intensity for each note in chromagram over the segment
        currentChord = chromagram[:, segmentStart:onsetFrame + 1].sum(axis=1)

        noteDurationRational = noteDurations[segmentNumber]

        if noteDurationRational != 0:
            midiValues = []
            isSustained = False

            # use the loudest frame in the first half of the segment, as the end contains the next note's attack
            # skip the first 2 frames, as the rms window still overlaps the previous sound there
            halfLength = max(1, currentNoteFrames // 2)
            loudnessStart = segmentStart + min(2, halfLength - 1)
            segmentLoudness = rms[loudnessStart:segmentStart + halfLength].max()

            isSilent = segmentLoudness <= silenceThreshold
            hasMusicStarted = hasMusicStarted or not isSilent

            if not isSilent:
                # average the semitones without the last 3 frames, which hold the next note's attack
                semitonesEnd = max(segmentStart + 1, onsetFrame + 1 - 3)
                segmentSemitones = semitones[:, segmentStart:semitonesEnd].mean(axis=1)

                # find the notes and their octaves
                midiValues = findMidiValues(
                    currentChord / currentNoteFrames,
                    segmentSemitones,
                    noteTemplates)

                # compare just before the onset to the attack, to leave out notes which are still sounding
                # nothing can still be sounding if the recording started with this note
                if segmentStart > FIRST_ATTACK_FRAMES + 1 and midiValues:
                    onset = segmentStart - 1
                    attackEnd = max(onset, min(onset + 3, onsetFrame - 1))

                    previousOnset = onsetFrames[segmentNumber - 2] if segmentNumber >= 2 else 0

                    struckNotes = findStruckNotes(
                        midiValues,
                        findStrengthsBefore(semitones, onset, previousOnset),
                        semitones[:, onset:attackEnd + 1].max(axis=1),
                        noteTemplates)

                    if struckNotes:
                        midiValues = struckNotes
                    else:
                        # nothing was played, unless there was no earlier note which could still be sounding
                        isSustained = len(scoreChords) > 0 and scoreChords[-1][0] != [0]

            # add rest instead of a chord if silent or no notes in chord
            if len(midiValues) == 0: 
                midiValues.append(0)

            # leave out leading silence, so the score begins with the first sound. The audio itself
            # isn't trimmed, as that would change the detected onsets and tempo
            # TODO: look into downbeat detection. The first sound is assumed to be beat 1, which puts
            # the barlines in the wrong place for pieces that start with a pickup or an intentional rest
            if isSustained:
                scoreChords[-1][1] += noteDurationRational
            elif hasMusicStarted:
                scoreChords.append([midiValues, noteDurationRational])

        segmentStart = onsetFrame + 1

    for index, (midiValues, duration) in enumerate(scoreChords):
        # a piano score has 2 staves, the treble clef above the bass clef
        for staffNumber, isTreble in ((1, True), (2, False)):
            # a MIDI value of 0 is a rest, which a staff also has when all of the notes belong to the other
            staffValues = [value for value in midiValues if value and (value >= MIDDLE_C) == isTreble]
            chord = Chord(staffValues or [0], duration)

            # the tempo goes above the first chord, and applies to the whole score
            if index == 0 and isTreble:
                chord.metronome = createTempoMark(tempo)

            part.add_chord(chord, staff_number=staffNumber)

    return score

def parseTempo(text):
    try:
        tempo = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text}")

    # far outside of this range the score takes forever to build, or can't be built at all
    if not 10 <= tempo <= 1000:
        raise argparse.ArgumentTypeError(f"must be from 10 to 1000, not {text}")

    return tempo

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
    parser.add_argument(
        "--tempo",
        type=parseTempo,
        help="tempo in quarter notes per minute, from 10 to 1000 (default: detected from the audio)")
    args = parser.parse_args()

    # use the path as given, otherwise look for it in the test audio folder
    filePath = args.filename if args.filename.is_file() else audioDir / args.filename
    if not filePath.is_file():
        parser.error(f"audio file not found: {args.filename}")

    score = buildScoreFromAudioFile(filePath, args.tempo)

    xml_path = (testsDir / "results" / filePath.name).with_suffix('.xml')
    score.export_xml(xml_path)
    
