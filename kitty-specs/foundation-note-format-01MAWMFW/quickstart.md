# Try it

```bash
python3 -m venv venv && venv/bin/pip install -r requirements-dev.txt    # tests only, small
venv/bin/python -m pytest -q
PIP_CONSTRAINT=constraints.txt PIP_BUILD_CONSTRAINT=constraints.txt \
  venv/bin/pip install -r requirements.txt                              # the program, about 3 GB; needs ffmpeg
.claude/skills/tab-develop/scripts/heavy.sh venv/bin/python main.py data/input/<clip>.mp4
.claude/skills/tab-develop/scripts/heavy.sh venv/bin/python main.py <file> --strings 7 --tuning drop-a --capo 2 -o /tmp/tab
venv/bin/python -m src.notes data/output/<clip>.notes.json              # valid: 35 notes
```
