import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from generateScoreFromAudioFile import buildScoreFromAudioFile

if __name__ == '__main__':
    filename = "Reference Scales_On C.mp3"
    testDir = Path(__file__).resolve().parent
    filePath = testDir / "audio" / filename

    score = buildScoreFromAudioFile(filePath)

    xml_path = (testDir / "results" / filename).with_suffix('.xml')
    score.export_xml(xml_path)