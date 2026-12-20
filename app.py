"""
Root entrypoint for AI-Based Multi-Bias Detection System.
Allows running `python app.py` directly from either the workspace root or inside bias_detection_system/.
"""

import os
import sys

# Add bias_detection_system to path
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(ROOT_DIR, "bias_detection_system")

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

# Switch working directory to bias_detection_system to ensure templates and static are located
os.chdir(PROJECT_DIR)

from app import app, PORT, DEBUG_MODE

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT, debug=DEBUG_MODE, use_reloader=False)
