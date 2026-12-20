#!/bin/bash
# Builds audio/hr-meeting-long.wav: the meeting repeated 12 times (29 min 46 s), as in the video.
# Requires ffmpeg.
set -e
cd "$(dirname "$0")/audio"
for i in $(seq 12); do echo "file 'hr-meeting.wav'"; done > long-list.txt
ffmpeg -hide_banner -loglevel error -y -f concat -safe 0 -i long-list.txt -c copy hr-meeting-long.wav
rm -f long-list.txt
ffprobe -hide_banner hr-meeting-long.wav 2>&1 | grep Duration
