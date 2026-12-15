# EdyBuddy (Beta)

Download YouTube, Instagram, Pinterest, Facebook and TikTok videos that open straight in Adobe Premiere Pro. By **KAUSHAN**.

**[Follow KAUSHAN on Facebook](https://www.facebook.com/KaushanOfficial)**

## Download

| Your computer | |
|---|---|
| **Windows 10 / 11** | **[Download for Windows](https://github.com/vivekkaushan/K-Downloader/releases/latest/download/K-Downloader-Windows-Setup.exe)** |
| **Mac with Apple chip** (M1 and later) | **[Download for Mac](https://github.com/vivekkaushan/K-Downloader/releases/latest/download/K-Downloader-macOS-Apple-Silicon.dmg)** |
| **Intel Mac** | **[Download for Intel Mac](https://github.com/vivekkaushan/K-Downloader/releases/latest/download/K-Downloader-macOS-Intel.dmg)** |

Install once. After that the app tells you when there is a new version and **updates itself**.

### First launch

The app isn't code-signed (that needs paid developer accounts), so your system warns you once:

- **Sync Buddy:** line up camera clips and audio recordings by their sound (or an XML sequence from Premiere Pro) and export an XML timeline for Premiere. Drop in files or folders (4K and 8K included, only the sound is read) and play the result back to check it. Camera folders become their own layers (Cam 01, Cam 02… and Audio) on a Premiere-style timeline.
- **Windows:** choose **More info → Run anyway**.
- **Mac:** open the app, then go to **System Settings → Privacy & Security → Open Anyway**.

## Features

- 720p, 1080p, 2K and 4K, saved as H.264 + AAC MP4 for editing
- MP3, WAV and M4A audio
- Instagram photos, reels and multi-photo posts (public posts only)
- Pinterest video, photo and GIF pins
- Save any video's thumbnail as a picture
- Remove hidden file info (tags, XMP, Content Credentials, EXIF) from your own videos and photos, making a clean copy
- Split a song into vocals and music (WAV or MP3), on your computer. The first use downloads a 166 MB model (HT-Demucs, MIT) once; your audio is never uploaded
- Playlists, download queue and history
- Choose any save folder (Downloads by default)
- Convert videos Premiere can't open

Download only content you own or have permission to save.

## For developers

```bash
python3 -m pip install -r src/requirements.txt
python3 src/playlist_downloader.py
python3 -m unittest discover -s tests
```

**Releasing an update:** raise the version in `VERSION.txt` and `src/kdownloader/constants.py`, then push to `main`. GitHub Actions builds Windows and Mac and publishes the release.

## Privacy

Settings and history stay in `~/.k_downloader`. The app contacts the sites you paste links from, and GitHub to check for new versions.

See `THIRD-PARTY-NOTICES.md` for licences.
