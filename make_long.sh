#!/bin/bash
# Builds audio/long-meeting.wav: the French meeting repeated 13 times (29 min 45 s), as in the video.
# Requires ffmpeg.
set -e
cd "$(dirname "$0")/audio"
for i in $(seq 13); do echo "file 'hr-meeting.fr.wav'"; done > long-list.txt
ffmpeg -hide_banner -loglevel error -y -f concat -safe 0 -i long-list.txt -c copy long-meeting.wav
rm -f long-list.txt
ffprobe -hide_banner long-meeting.wav 2>&1 | grep Duration
