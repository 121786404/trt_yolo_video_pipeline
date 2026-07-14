#!/usr/bin/env python3

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from export_trtyolo_ixrt import main


if __name__ == "__main__":
    main("yolo26l")
