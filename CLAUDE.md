# Project instructions

## Generated score history

- `src/tests/results/bach-prelude-c-major-156935.xml` and `src/tests/results/Reference Scales_On C.xml` show how the score generation has changed over the commits.
- When a change makes either file come out differently, regenerate it and commit it in the same commit as the change. Only commit the files that changed.
- Generate them with the default tempo, as in `python src/generateScoreFromAudioFile.py bach-prelude-c-major-156935.mp3`, which writes to `src/tests/results`.
