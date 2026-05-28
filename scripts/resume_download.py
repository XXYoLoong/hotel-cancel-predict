"""断点续传下载 hotel_bookings.csv（网络不稳定时使用）。"""
import subprocess
import sys
from pathlib import Path

URL = "https://cdn.jsdelivr.net/gh/aaqibqadeer/Hotel-booking-demand@master/hotel_bookings.csv"
DEST = Path(__file__).resolve().parent.parent / "data" / "raw" / "hotel_bookings.csv"
TARGET_SIZE = 15_500_000

DEST.parent.mkdir(parents=True, exist_ok=True)

for i in range(30):
    size = DEST.stat().st_size if DEST.exists() else 0
    print(f"Attempt {i+1}, current size: {size}")
    if size >= TARGET_SIZE:
        print("Download complete.")
        sys.exit(0)
    cmd = ["curl.exe", "-L", "-C", "-", "--retry", "3", "-o", str(DEST), URL]
    subprocess.run(cmd)
    size = DEST.stat().st_size if DEST.exists() else 0
    if size >= TARGET_SIZE:
        print("Download complete.")
        sys.exit(0)

print("Failed to complete download")
sys.exit(1)
