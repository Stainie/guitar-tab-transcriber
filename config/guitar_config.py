# Thresholds of the video part. Strings, tuning, capo and frets are in src/notes.

# Fretboard detection
FRETBOARD_MIN_AREA_RATIO = 0.15  # Minimum 15% of frame
FRETBOARD_MAX_AREA_RATIO = 0.80  # Maximum 80% of frame
FRETBOARD_ASPECT_RATIO_MIN = 1.5  # Width should be > 1.5x height
FRETBOARD_ASPECT_RATIO_MAX = 6.0  # Width should be < 6x height

# String detection
STRING_DETECTION_SENSITIVITY = 30  # Hough transform threshold
STRING_MIN_LENGTH_RATIO = 0.3  # Minimum 30% of fretboard width

# Calibration
CALIBRATION_FRAMES_REQUIRED = 5  # Number of frames needed for calibration
