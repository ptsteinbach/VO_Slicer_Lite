# VO_Slicer_Lite

A take-selection tool for voice-over production. VO_Slicer_Lite takes a recording script and a batch of raw audio files, matches likely takes to each line, and presents them for review.

## What it does

Recording sessions generate far more audio than makes it to the final mix, alternate takes, false starts, and multiple passes at the same line. VO_Slicer_Lite speeds up the editorial pass that follows a session by automatically identifying candidate clips for each script line, rather than requiring a manual scrub through raw session audio.

## Workflow

1. **Input**: Provide a recording script (the lines that were read) and the corresponding raw audio files from the session.
2. **Match**: The tool scans the audio and surfaces likely takes for each line in the script.
3. **Review**: Audition the candidate clips directly, no need to jump back into a separate DAW session for a first pass.
4. **Trim**: Adjust clip boundaries on the takes you want to keep.
5. **Export**: Output the selected, trimmed clips ready for the next stage of the production pipeline.

## Why it exists

Built out of Steinbach Sound's day-to-day production work to cut down the manual editorial time between a recording session and a usable set of clips, developed with generative AI assistance as part of an ongoing practice of building custom tooling for voice production workflows.

## Status

This is a "lite" version of an internal production tool, shared here to show the approach rather than as a polished public release.

---
Peter Steinbach, Sound Designer & VO Designer
[Demo Reel](https://bear-opossum-37yc.squarespace.com/) · [LinkedIn](https://linkedin.com/in/steinbachsound)
