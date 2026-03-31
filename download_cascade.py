"""
download_cascade.py
Downloads haarcascade_frontalface_default.xml from the official OpenCV repo.
Run once before starting main.py.

Usage:
    python download_cascade.py
"""

import urllib.request
import os

URL  = ("https://raw.githubusercontent.com/opencv/opencv/master/"
        "data/haarcascades/haarcascade_frontalface_default.xml")
DEST = "haarcascade_frontalface_default.xml"

if os.path.exists(DEST):
    print(f"[INFO] '{DEST}' already exists — nothing to do.")
else:
    print(f"[INFO] Downloading Haar Cascade ...")
    urllib.request.urlretrieve(URL, DEST)
    print(f"[INFO] Saved to '{DEST}'")
