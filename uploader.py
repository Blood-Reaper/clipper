"""
YouTube upload module using the YouTube Data API v3.
Handles OAuth2 authentication and video uploads.
"""
import os
import time
import json
import httplib2
from pathlib import Path

from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from googleapiclient.errors import HttpError


SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
TOKEN_FILE = "youtube_token.json"

# Retry settings for resumable uploads
MAX_RETRIES = 5
RETRIABLE_STATUS_CODES = [500, 502, 503, 504]


def get_authenticated_service(client_secrets_file: str = "client_secret.json"):
    """
    Authenticate with YouTube Data API using OAuth2.
    First run will open a browser for consent. Subsequent runs use cached token.
    """
    creds = None

    if os.path.exists(TOKEN_FILE):
        creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)

    if not creds or not creds.valid:
        refreshed = False
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
                refreshed = True
            except RefreshError:
                # Token revoked/expired for good → fall back to a fresh consent flow
                creds = None
        if not refreshed:
            if not os.path.exists(client_secrets_file):
                raise FileNotFoundError(
                    f"\n{'='*60}\n"
                    f"YouTube upload requires OAuth2 credentials.\n\n"
                    f"1. Go to https://console.cloud.google.com/apis/credentials\n"
                    f"2. Create an OAuth 2.0 Client ID (Desktop app)\n"
                    f"3. Download the JSON and save as '{client_secrets_file}'\n"
                    f"4. Enable the YouTube Data API v3\n"
                    f"{'='*60}"
                )
            flow = InstalledAppFlow.from_client_secrets_file(
                client_secrets_file, SCOPES
            )
            creds = flow.run_local_server(port=0)

        # Save credentials for future runs
        with open(TOKEN_FILE, "w") as f:
            f.write(creds.to_json())

    return build("youtube", "v3", credentials=creds)


def upload_clip(
    youtube,
    file_path: str,
    title: str,
    description: str = "",
    tags: list[str] = None,
    category_id: str = "22",  # People & Blogs
    privacy_status: str = "private",
    is_short: bool = True,
) -> dict:
    """
    Upload a video clip to YouTube.
    
    Args:
        youtube: Authenticated YouTube API service
        file_path: Path to the video file
        title: Video title (max 100 chars)
        description: Video description
        tags: List of tags
        category_id: YouTube category ID
        privacy_status: 'private', 'unlisted', or 'public'
        is_short: If True, adds #Shorts to title/description
    
    Returns:
        Dict with upload result including video ID and URL
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Video file not found: {file_path}")

    # Add #Shorts tag for YouTube Shorts
    if is_short:
        if "#Shorts" not in title:
            # Reserve room so truncation below can't cut the tag off
            title = f"{title[:100 - len(' #Shorts')]} #Shorts"
        if "#Shorts" not in description:
            description = f"{description}\n\n#Shorts"

    # Truncate title to YouTube's limit
    title = title[:100]

    body = {
        "snippet": {
            "title": title,
            "description": description,
            "tags": tags or [],
            "categoryId": category_id,
        },
        "status": {
            "privacyStatus": privacy_status,
            "selfDeclaredMadeForKids": False,
        },
    }

    media = MediaFileUpload(
        file_path,
        mimetype="video/mp4",
        resumable=True,
        chunksize=1024 * 1024,  # 1MB chunks
    )

    request = youtube.videos().insert(
        part=",".join(body.keys()),
        body=body,
        media_body=media,
    )

    # Execute resumable upload with retries
    response = None
    retry = 0
    while response is None:
        try:
            status, response = request.next_chunk()
            if status:
                progress = int(status.progress() * 100)
                print(f"  Uploading... {progress}%")
        except HttpError as e:
            if e.resp.status in RETRIABLE_STATUS_CODES:
                retry += 1
                if retry > MAX_RETRIES:
                    raise
                wait = 2**retry
                print(f"  Retriable error {e.resp.status}, retrying in {wait}s...")
                time.sleep(wait)
            else:
                raise
        except (httplib2.HttpLib2Error, ConnectionError, TimeoutError, OSError) as e:
            # Dropped connection mid-upload: resumable uploads can simply continue
            retry += 1
            if retry > MAX_RETRIES:
                raise
            wait = 2**retry
            print(f"  Network error ({e}), retrying in {wait}s...")
            time.sleep(wait)

    video_id = response["id"]
    return {
        "video_id": video_id,
        "url": f"https://youtube.com/watch?v={video_id}",
        "title": title,
        "status": privacy_status,
    }


def upload_all_clips(
    clips: list[dict],
    client_secrets_file: str = "client_secret.json",
    category_id: str = "22",
    privacy_status: str = "private",
    default_tags: list[str] = None,
    source_title: str = "",
) -> list[dict]:
    """
    Upload all successfully cut clips to YouTube.
    
    Returns:
        List of clip dicts with added upload info
    """
    youtube = get_authenticated_service(client_secrets_file)

    results = []
    for clip in clips:
        if clip.get("status") != "success" or not clip.get("file_path"):
            clip["upload_status"] = "skipped"
            results.append(clip)
            continue

        try:
            tags = list(set(
                (default_tags or [])
                + clip.get("hashtags", [])
            ))
            # Remove # prefix from hashtags for YouTube tags
            tags = [t.lstrip("#") for t in tags]

            description = (
                f"{clip.get('suggested_caption', '')}\n\n"
                f"Clipped from: {source_title}\n\n"
                f"{' '.join(clip.get('hashtags', []))}"
            )

            result = upload_clip(
                youtube=youtube,
                file_path=clip["file_path"],
                title=clip.get("title", "Viral Clip"),
                description=description,
                tags=tags,
                category_id=category_id,
                privacy_status=privacy_status,
                is_short=clip.get("duration_seconds", 60) <= 60,
            )

            clip["upload_status"] = "uploaded"
            clip["youtube_url"] = result["url"]
            clip["youtube_video_id"] = result["video_id"]

        except FileNotFoundError as e:
            clip["upload_status"] = f"error: {e}"
        except Exception as e:
            clip["upload_status"] = f"error: {e}"

        results.append(clip)

    return results
