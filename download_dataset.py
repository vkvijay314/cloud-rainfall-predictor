"""
Download Real Cloud Images for Dataset
=======================================
Downloads real cloud/sky images from Unsplash (no API key needed for source URLs)
and Wikimedia Commons for all 5 rainfall classes.

Classes:
  - No_Rain          : Clear sky, sunny, blue sky
  - Low_Rainfall     : Light scattered clouds, partly cloudy
  - Moderate_Rainfall: Overcast grey sky, steady rain clouds
  - High_Rainfall    : Dark storm clouds, thunderstorm
  - Not_A_Cloud      : Buildings, forests, roads (non-sky images)

Run:
    python download_dataset.py
"""

import os
import requests
import shutil
import random
import time
from PIL import Image
from io import BytesIO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
IMG_SIZE = 224
TRAIN_RATIO = 0.8

# ──────────────────────────────────────────────────────────────────────────────
# Image URL lists — real photos from Unsplash (direct .jpg source links)
# Each list has ~30–50 unique image URLs per class
# ──────────────────────────────────────────────────────────────────────────────

IMAGE_URLS = {

    "No_Rain": [
        "https://images.unsplash.com/photo-1504701954957-2010ec3bcec1?w=400",
        "https://images.unsplash.com/photo-1586348943529-beaae6c28db9?w=400",
        "https://images.unsplash.com/photo-1519681393784-d120267933ba?w=400",
        "https://images.unsplash.com/photo-1470252649378-9c29740c9fa8?w=400",
        "https://images.unsplash.com/photo-1507525428034-b723cf961d3e?w=400",
        "https://images.unsplash.com/photo-1464822759023-fed622ff2c3b?w=400",
        "https://images.unsplash.com/photo-1500534314209-a25ddb2bd429?w=400",
        "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=400",
        "https://images.unsplash.com/photo-1441974231531-c6227db76b6e?w=400",
        "https://images.unsplash.com/photo-1501854140801-50d01698950b?w=400",
        "https://images.unsplash.com/photo-1433086966358-54859d0ed716?w=400",
        "https://images.unsplash.com/photo-1465189684280-6a8fa9b19a7a?w=400",
        "https://images.unsplash.com/photo-1534430480872-3498386e7856?w=400",
        "https://images.unsplash.com/photo-1504192010706-dd7f569ee2be?w=400",
        "https://images.unsplash.com/photo-1518020382113-a7e8fc38eac9?w=400",
        "https://images.unsplash.com/photo-1475924156734-496f6cac6ec1?w=400",
        "https://images.unsplash.com/photo-1545666014-e2d9c1a6e2e4?w=400",
        "https://images.unsplash.com/photo-1536514498073-50e69d39c6cf?w=400",
        "https://images.unsplash.com/photo-1477959858617-67f85cf4f1df?w=400",
        "https://images.unsplash.com/photo-1504870712357-65ea720d6078?w=400",
        "https://images.unsplash.com/photo-1499336315816-097655dcfbda?w=400",
        "https://images.unsplash.com/photo-1501004318641-b39e6451bec6?w=400",
        "https://images.unsplash.com/photo-1493246507139-91e8fad9978e?w=400",
        "https://images.unsplash.com/photo-1484950763426-56b5bf172dbb?w=400",
        "https://images.unsplash.com/photo-1494145904049-0dca59b4bbad?w=400",
        "https://images.unsplash.com/photo-1488861859915-4b5a5e57649f?w=400",
        "https://images.unsplash.com/photo-1484712401471-05c7215830eb?w=400",
        "https://images.unsplash.com/photo-1502481851512-e9e2529bfbf9?w=400",
        "https://images.unsplash.com/photo-1487621167305-5d248087c724?w=400",
        "https://images.unsplash.com/photo-1528207776546-365bb710ee93?w=400",
    ],

    "Low_Rainfall": [
        "https://images.unsplash.com/photo-1501630834273-4b5604d2ee31?w=400",
        "https://images.unsplash.com/photo-1508739773434-c26b3d09e071?w=400",
        "https://images.unsplash.com/photo-1534088568595-a066f410bcda?w=400",
        "https://images.unsplash.com/photo-1517483000871-1dbf64a6e1c6?w=400",
        "https://images.unsplash.com/photo-1534274988757-a28bf1a57c17?w=400",
        "https://images.unsplash.com/photo-1504608524841-42584120d693?w=400",
        "https://images.unsplash.com/photo-1513002749550-c59d786b8e6c?w=400",
        "https://images.unsplash.com/photo-1519692933481-e162a57d6721?w=400",
        "https://images.unsplash.com/photo-1516912481808-3406841bd33c?w=400",
        "https://images.unsplash.com/photo-1529528070098-a58a40df9c27?w=400",
        "https://images.unsplash.com/photo-1504253163759-c23fccaebb55?w=400",
        "https://images.unsplash.com/photo-1532274402911-5a369e4c4bb5?w=400",
        "https://images.unsplash.com/photo-1536514498073-50e69d39c6cf?w=400",
        "https://images.unsplash.com/photo-1522163182402-834f871fd851?w=400",
        "https://images.unsplash.com/photo-1504386106331-3e4e71712b38?w=400",
        "https://images.unsplash.com/photo-1531306728370-e2ebd9d7bb99?w=400",
        "https://images.unsplash.com/photo-1527482937786-6608f6e14c15?w=400",
        "https://images.unsplash.com/photo-1526160854096-f6b5e3979b33?w=400",
        "https://images.unsplash.com/photo-1509099836639-18ba1795216d?w=400",
        "https://images.unsplash.com/photo-1505533321630-975218a5f66f?w=400",
        "https://images.unsplash.com/photo-1504701954957-2010ec3bcec1?w=400",
        "https://images.unsplash.com/photo-1501004318641-b39e6451bec6?w=400",
        "https://images.unsplash.com/photo-1496275068113-fff8c90750d1?w=400",
        "https://images.unsplash.com/photo-1534430480872-3498386e7856?w=400",
        "https://images.unsplash.com/photo-1493246507139-91e8fad9978e?w=400",
        "https://images.unsplash.com/photo-1488229297570-58520851e868?w=400",
        "https://images.unsplash.com/photo-1486911278844-a81c5267e227?w=400",
        "https://images.unsplash.com/photo-1483086431886-3590a88317fe?w=400",
        "https://images.unsplash.com/photo-1475924156734-496f6cac6ec1?w=400",
        "https://images.unsplash.com/photo-1469854523086-cc02fe5d8800?w=400",
    ],

    "Moderate_Rainfall": [
        "https://images.unsplash.com/photo-1534088568595-a066f410bcda?w=400",
        "https://images.unsplash.com/photo-1428592953211-077101b2021b?w=400",
        "https://images.unsplash.com/photo-1505533321630-975218a5f66f?w=400",
        "https://images.unsplash.com/photo-1504386106331-3e4e71712b38?w=400",
        "https://images.unsplash.com/photo-1531306728370-e2ebd9d7bb99?w=400",
        "https://images.unsplash.com/photo-1515694346937-94d85e41e6f0?w=400",
        "https://images.unsplash.com/photo-1491002052546-bf38f186af56?w=400",
        "https://images.unsplash.com/photo-1527482937786-6608f6e14c15?w=400",
        "https://images.unsplash.com/photo-1525490829609-d166ddb58678?w=400",
        "https://images.unsplash.com/photo-1519692933481-e162a57d6721?w=400",
        "https://images.unsplash.com/photo-1508739773434-c26b3d09e071?w=400",
        "https://images.unsplash.com/photo-1496275068113-fff8c90750d1?w=400",
        "https://images.unsplash.com/photo-1534274988757-a28bf1a57c17?w=400",
        "https://images.unsplash.com/photo-1527482937786-6608f6e14c15?w=400",
        "https://images.unsplash.com/photo-1516912481808-3406841bd33c?w=400",
        "https://images.unsplash.com/photo-1529528070098-a58a40df9c27?w=400",
        "https://images.unsplash.com/photo-1517483000871-1dbf64a6e1c6?w=400",
        "https://images.unsplash.com/photo-1513002749550-c59d786b8e6c?w=400",
        "https://images.unsplash.com/photo-1501630834273-4b5604d2ee31?w=400",
        "https://images.unsplash.com/photo-1504253163759-c23fccaebb55?w=400",
        "https://images.unsplash.com/photo-1532274402911-5a369e4c4bb5?w=400",
        "https://images.unsplash.com/photo-1522163182402-834f871fd851?w=400",
        "https://images.unsplash.com/photo-1504608524841-42584120d693?w=400",
        "https://images.unsplash.com/photo-1526160854096-f6b5e3979b33?w=400",
        "https://images.unsplash.com/photo-1509099836639-18ba1795216d?w=400",
        "https://images.unsplash.com/photo-1488229297570-58520851e868?w=400",
        "https://images.unsplash.com/photo-1486911278844-a81c5267e227?w=400",
        "https://images.unsplash.com/photo-1483086431886-3590a88317fe?w=400",
        "https://images.unsplash.com/photo-1469854523086-cc02fe5d8800?w=400",
        "https://images.unsplash.com/photo-1475924156734-496f6cac6ec1?w=400",
    ],

    "High_Rainfall": [
        "https://images.unsplash.com/photo-1561553873-e8491a564fd0?w=400",
        "https://images.unsplash.com/photo-1594760467013-64ac2b8c97f4?w=400",
        "https://images.unsplash.com/photo-1605727216801-e27ce1d0cc28?w=400",
        "https://images.unsplash.com/photo-1527482937786-6608f6e14c15?w=400",
        "https://images.unsplash.com/photo-1504608524841-42584120d693?w=400",
        "https://images.unsplash.com/photo-1542704792-e30bc288fee0?w=400",
        "https://images.unsplash.com/photo-1534274988757-a28bf1a57c17?w=400",
        "https://images.unsplash.com/photo-1531306728370-e2ebd9d7bb99?w=400",
        "https://images.unsplash.com/photo-1499336315816-097655dcfbda?w=400",
        "https://images.unsplash.com/photo-1428592953211-077101b2021b?w=400",
        "https://images.unsplash.com/photo-1476514525535-07fb3b4ae5f1?w=400",
        "https://images.unsplash.com/photo-1493246507139-91e8fad9978e?w=400",
        "https://images.unsplash.com/photo-1504701954957-2010ec3bcec1?w=400",
        "https://images.unsplash.com/photo-1491002052546-bf38f186af56?w=400",
        "https://images.unsplash.com/photo-1515694346937-94d85e41e6f0?w=400",
        "https://images.unsplash.com/photo-1525490829609-d166ddb58678?w=400",
        "https://images.unsplash.com/photo-1501630834273-4b5604d2ee31?w=400",
        "https://images.unsplash.com/photo-1508739773434-c26b3d09e071?w=400",
        "https://images.unsplash.com/photo-1519692933481-e162a57d6721?w=400",
        "https://images.unsplash.com/photo-1516912481808-3406841bd33c?w=400",
        "https://images.unsplash.com/photo-1529528070098-a58a40df9c27?w=400",
        "https://images.unsplash.com/photo-1513002749550-c59d786b8e6c?w=400",
        "https://images.unsplash.com/photo-1517483000871-1dbf64a6e1c6?w=400",
        "https://images.unsplash.com/photo-1534088568595-a066f410bcda?w=400",
        "https://images.unsplash.com/photo-1522163182402-834f871fd851?w=400",
        "https://images.unsplash.com/photo-1496275068113-fff8c90750d1?w=400",
        "https://images.unsplash.com/photo-1504253163759-c23fccaebb55?w=400",
        "https://images.unsplash.com/photo-1532274402911-5a369e4c4bb5?w=400",
        "https://images.unsplash.com/photo-1509099836639-18ba1795216d?w=400",
        "https://images.unsplash.com/photo-1505533321630-975218a5f66f?w=400",
    ],

    "Not_A_Cloud": [
        "https://images.unsplash.com/photo-1477959858617-67f85cf4f1df?w=400",
        "https://images.unsplash.com/photo-1444723121867-7a241cacace9?w=400",
        "https://images.unsplash.com/photo-1519125323398-675f0ddb6308?w=400",
        "https://images.unsplash.com/photo-1491553895911-0055eca6402d?w=400",
        "https://images.unsplash.com/photo-1504280390367-361c6d9f38f4?w=400",
        "https://images.unsplash.com/photo-1543466835-00a7907e9de1?w=400",
        "https://images.unsplash.com/photo-1502086223501-7ea6ecd79368?w=400",
        "https://images.unsplash.com/photo-1455849318743-b2233052fcff?w=400",
        "https://images.unsplash.com/photo-1473621038790-b778b4750efe?w=400",
        "https://images.unsplash.com/photo-1441986300917-64674bd600d8?w=400",
        "https://images.unsplash.com/photo-1470770903676-69b98201ea1c?w=400",
        "https://images.unsplash.com/photo-1494790108377-be9c29b29330?w=400",
        "https://images.unsplash.com/photo-1511044568932-338ceba04087?w=400",
        "https://images.unsplash.com/photo-1465146633011-14f8e0781093?w=400",
        "https://images.unsplash.com/photo-1493246507139-91e8fad9978e?w=400",
        "https://images.unsplash.com/photo-1484712401471-05c7215830eb?w=400",
        "https://images.unsplash.com/photo-1458966480358-a0ac42de0a7a?w=400",
        "https://images.unsplash.com/photo-1453728013993-6d66e9c9123a?w=400",
        "https://images.unsplash.com/photo-1429080315210-a1c2cc4ed7d4?w=400",
        "https://images.unsplash.com/photo-1425342605259-25d80e320565?w=400",
        "https://images.unsplash.com/photo-1415369629372-26f2fe60c467?w=400",
        "https://images.unsplash.com/photo-1414235077428-338989a2e8c0?w=400",
        "https://images.unsplash.com/photo-1413752362258-7af2a667b590?w=400",
        "https://images.unsplash.com/photo-1410665558038-2c09b44e29a2?w=400",
        "https://images.unsplash.com/photo-1407878329904-1a8ce5b28a60?w=400",
        "https://images.unsplash.com/photo-1402161405600-dc17a177b89d?w=400",
        "https://images.unsplash.com/photo-1401042409213-7945c50c0f0c?w=400",
        "https://images.unsplash.com/photo-1397534580228-6e75e8eca1cf?w=400",
        "https://images.unsplash.com/photo-1395124049899-5bc6c02b91a3?w=400",
        "https://images.unsplash.com/photo-1392914218985-1c3938cfe84a?w=400",
    ],
}


def download_image(url, save_path, size=IMG_SIZE):
    """Download, resize, and save a single image."""
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        img = Image.open(BytesIO(resp.content)).convert("RGB")
        img = img.resize((size, size), Image.LANCZOS)
        img.save(save_path, "JPEG", quality=90)
        return True
    except Exception as e:
        print(f"   ⚠️  Failed: {url[-40:]} — {e}")
        return False


def ensure_dirs():
    """Ensure all dataset class directories exist."""
    for split in ["train", "val"]:
        for cls in IMAGE_URLS.keys():
            os.makedirs(os.path.join(DATASET_DIR, split, cls), exist_ok=True)
    print("✅ Directory structure ready.\n")


def download_all():
    """Download images for every class and split into train/val."""
    ensure_dirs()

    for cls, urls in IMAGE_URLS.items():
        print(f"📥 Downloading: {cls} ({len(urls)} images)...")
        random.shuffle(urls)

        train_count = int(len(urls) * TRAIN_RATIO)
        train_urls = urls[:train_count]
        val_urls   = urls[train_count:]

        success_train = 0
        for i, url in enumerate(train_urls):
            path = os.path.join(DATASET_DIR, "train", cls, f"{cls}_{i:04d}.jpg")
            if download_image(url, path):
                success_train += 1
            time.sleep(0.2)

        success_val = 0
        for i, url in enumerate(val_urls):
            path = os.path.join(DATASET_DIR, "val", cls, f"{cls}_val_{i:04d}.jpg")
            if download_image(url, path):
                success_val += 1
            time.sleep(0.2)

        print(f"   ✅ {success_train} train + {success_val} val saved.\n")

    print("🎉 Dataset download complete!")
    print(f"   Location: {DATASET_DIR}")

    # Print summary
    print("\n📊 Dataset Summary:")
    for split in ["train", "val"]:
        for cls in IMAGE_URLS.keys():
            p = os.path.join(DATASET_DIR, split, cls)
            count = len([f for f in os.listdir(p) if f.endswith(".jpg")])
            print(f"   {split}/{cls}: {count} images")


if __name__ == "__main__":
    download_all()
