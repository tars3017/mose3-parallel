"""Downloads the DROID videos that the suite's profiles read (benchmarks/videos/ in clips.json) from DROID's public
bucket.

DROID (https://droid-dataset.github.io/, CC BY 4.0) publishes every raw episode it recorded. Each video here is the
first exterior camera's recording of one episode, unmodified; each clip's `source` names its episode and camera.

The broad profile's episodes were picked by a fixed rule, without looking at their content: for each of DROID's labs,
the dates one third and two thirds into the lab's list of dates with successful episodes, and on each date the first
episode whose first exterior camera recorded at least 300 frames.

    python benchmarks/fetch_droid.py

Videos already present are kept (delete one to fetch it again). Every video is checked to hold enough frames for the
clips that read it.
"""

import argparse
import json
import re
import shutil
import urllib.parse
import urllib.request

import cv2

import common

API = "https://storage.googleapis.com/storage/v1/b/gresearch/o"
DOWNLOAD = "https://storage.googleapis.com/gresearch/"
ROOT = "robotics/droid_raw/1.0.1/"
VIDEO_FOLDER = "benchmarks/videos/"
REQUEST_TIMEOUT_S = 600     # one request: a listing page, or a whole video of tens of megabytes
LISTING_PAGE = 1000         # the largest page of the bucket's listing API
SOURCE = re.compile(r"DROID (?P<episode>\S+) \((?P<camera>\w+)\)")


def listing(prefix):
    """Returns the sub-folders and the files directly under `prefix` in the bucket."""
    folders, files, token = [], [], None
    while True:
        query = {"prefix": prefix, "delimiter": "/", "maxResults": LISTING_PAGE}
        if token:
            query["pageToken"] = token
        with urllib.request.urlopen(f"{API}?{urllib.parse.urlencode(query)}", timeout=REQUEST_TIMEOUT_S) as response:
            page = json.load(response)
        folders += page.get("prefixes", [])
        files += [item["name"] for item in page.get("items", [])]
        token = page.get("nextPageToken")
        if not token:
            return folders, files


def download(name, path):
    """Downloads bucket file `name` to `path` through a partial file, so that a stopped download leaves nothing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    with urllib.request.urlopen(DOWNLOAD + urllib.parse.quote(name), timeout=REQUEST_TIMEOUT_S) as response:
        with open(partial, "wb") as file:
            shutil.copyfileobj(response, file)
    partial.replace(path)


def camera_video(episode, camera):
    """Returns the bucket name of the video an episode's `camera` (ext1, ext2 or wrist) recorded."""
    _, files = listing(episode)
    metadata = next((name for name in files if name.split("/")[-1].startswith("metadata")), None)
    if metadata is None:
        raise SystemExit(f"{episode} has no metadata")
    with urllib.request.urlopen(DOWNLOAD + urllib.parse.quote(metadata), timeout=REQUEST_TIMEOUT_S) as response:
        serial = json.load(response)[f"{camera}_cam_serial"]
    return f"{episode}recordings/MP4/{serial}.mp4"


def frames_needed(entry):
    """Returns how many frames of its video a clip reads, from the first one."""
    start = entry.get("start_frame", 0)
    if "window" in entry:                                    # a stream clip
        count, interval = entry["window"] + entry["steps"], entry.get("frame_interval", 1)
    else:
        count, interval = entry["num_frames"], entry["frame_interval"]
    if interval == 0:                                        # spread over the video: as many distinct frames
        return start + count
    return start + (count - 1) * interval + 1


def frame_count(path):
    capture = cv2.VideoCapture(str(path))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=common.HelpFormatter)
    parser.add_argument("--profiles", nargs="+", default=list(common.PROFILES), choices=common.PROFILES,
                        help="profiles of clips.json whose DROID videos to fetch")
    args = parser.parse_args()
    clips_by_video = {}
    for profile in args.profiles:
        config = common.load_config(profile)
        for entry in config["offline"] + config["stream"]:
            if entry["video"].startswith(VIDEO_FOLDER):
                clips_by_video.setdefault(entry["video"], []).append(entry)

    for video, entries in clips_by_video.items():
        if (common.REPO / video).exists():
            continue
        source = next((entry["source"] for entry in entries if "source" in entry), None)
        match = SOURCE.fullmatch(source or "")
        if match is None:
            raise SystemExit(f"cannot read the source of {video}: {source!r}")
        download(camera_video(f"{ROOT}{match['episode']}/", match["camera"]), common.REPO / video)
        print(f"{entries[0]['id']}: {match['episode']} ({match['camera']})", flush=True)

    for video, entries in clips_by_video.items():
        frames, needed = frame_count(common.REPO / video), max(frames_needed(entry) for entry in entries)
        if frames < needed:
            raise SystemExit(f"{video} has {frames} frames; its clips read {needed}")
    print(f"{len(clips_by_video)} DROID videos in {VIDEO_FOLDER}")


if __name__ == "__main__":
    main()
