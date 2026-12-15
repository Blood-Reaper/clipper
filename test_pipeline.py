from pathlib import Path
import json
import subprocess
from unittest.mock import patch
import pytest

import analyzer
from analyzer import parse_time
from selection import select
from speech import ass, read_words, get_ffmpeg_path
from reframer import probe_video, reframe_clip


def words(n):
    return [(i,i+.85,"Stop." if i%5==4 else "Hello") for i in range(n)]


@pytest.mark.parametrize("n,count,low,high",[(300,10,15,60),(1300,5,120,300)])
def test_local_windows(n,count,low,high):
    results=select(words(n),[],count,low,high,n)
    ranges=sorted((parse_time(c["start_time"]),parse_time(c["end_time"])) for c in results)
    assert len(results)==count
    assert all(low<=round(b-a,3)<=high for a,b in ranges)
    assert all(b<=c for (a,b),(c,d) in zip(ranges,ranges[1:]))


def test_snap_and_fill():
    clips=select(words(200),[dict(start_time="00:11",end_time="00:33")],3,15,60,200)
    assert len(clips)==3 and clips[0]["selection"]=="AI"
    assert 34.85<=parse_time(clips[0]["end_time"])<=35
    assert clips[1]["selection"]=="local"


def test_caption_offsets_and_style(tmp_path):
    path=tmp_path/"words.json3"
    path.write_text(json.dumps({"events":[{"tStartMs":1000,"dDurationMs":900,
        "segs":[{"utf8":"Hello"},{"utf8":" world","tOffsetMs":470}]}]}))
    timed=read_words(str(path))
    assert timed==[(1,1.47,"Hello"),(1.47,1.9,"world")]
    data=ass(timed,1920,1080)
    assert data.count("Dialogue:")==2 and data.count("00DEFF")==2 and "Impact" in data
    assert "0:00:01.47" in data


def test_recover_and_cache(tmp_path):
    scan={}
    opts=dict(transcript="[00:00] Hello\n[00:30] Bye.",video_title="test",video_description="",api_key="fake",
              model="test",cache_dir=tmp_path,diagnostics=scan)
    clip=dict(start_time="00:00",end_time="00:30",virality_score=80)
    with patch("analyzer._call_openrouter",side_effect=[RuntimeError("outage"),json.dumps({"clips":[clip]})]) as mock:
        assert analyzer.analyze_transcript(**opts)
        assert scan["retried"]==1 and scan["failed"]==0
        assert analyzer.analyze_transcript(**opts)
        assert mock.call_count==2 and scan["cached"]==1


def test_scene_graph(tmp_path):
    from test_reframer import _make_face_video
    src=str(tmp_path/"face.mp4")
    _make_face_video(src,secs=2)
    result=reframe_clip(src,mode="scene",quality="720p")
    assert result["mode_used"]=="scene"
    assert probe_video(result["path"],get_ffmpeg_path())["width"]==720


def test_pipeline(tmp_path,monkeypatch):
    import clipper
    import sys
    def fake_extract(url,info,out,lang):
        out.extend(words(10))
    def fake_download(**kw):
        subprocess.run([get_ffmpeg_path(),"-loglevel","error","-f","lavfi","-i","color=c=blue:s=640x360",
                        "-f","lavfi","-i","sine=frequency=220","-t",str(kw["end_seconds"]-kw["start_seconds"]),
                        "-c:v","libx264","-c:a","aac",kw["output_path"]],check=True)
        return kw["output_path"]
    monkeypatch.setattr(clipper,"fetch_metadata",lambda url:dict(title="demo",duration=10,channel="demo",view_count=0))
    monkeypatch.setattr(clipper,"extract_transcript",fake_extract)
    monkeypatch.setattr("cutter.download_section",fake_download)
    monkeypatch.setattr(sys,"argv",["clipper.py","url","--local","--request","1 short","--min-duration","4",
                                  "--max-duration","6","--quality","480p","--config",str(tmp_path/"none"),
                                  "--output-dir",str(tmp_path)])
    clipper.main()
    clip=json.loads((tmp_path/"clip_report.json").read_text())["clips"][0]
    assert clip["status"]=="success"
    assert len(clip["renders"])==2
    assert all(Path(r["path"]).exists() and r["path"].endswith("_captioned.mp4") for r in clip["renders"])

def test_all_rate_limited_stops_and_reports():
    scan={}
    with patch("analyzer.requests.post") as post,patch("analyzer.time.sleep"):
        post.return_value.status_code=429
        post.return_value.text="limited"
        clips=analyzer.analyze_transcript("[00:00] First\n[00:30] Last","x","","key",model="single:free",diagnostics=scan)
        assert not clips and scan["failed"]==1 and scan["attempts"]==1
        assert scan["coverage"][0]["status"]=="error"


def test_word_boundaries_for_unpunctuated_auto_subtitles():
    results=select([(i,i+1,"Speech") for i in range(120)],[],2,15,25,120)
    assert len(results)==2 and results[0]["boundary"]=="word"


def test_credits_reported():
    with patch("analyzer._call_openrouter",side_effect=analyzer.InsufficientCreditsError("no credits")):
        scan={}
        assert not analyzer.analyze_transcript("[00:00] First\n[00:30] Last","x","","key",diagnostics=scan)
        assert scan["failed"]==1 and scan["coverage"][0]["status"]=="credits exhausted"

def test_two_speakers_cut_to_slide(tmp_path):
    import cv2
    import numpy as np
    from skimage import data
    path=str(tmp_path/"two.mp4")
    face=cv2.resize(cv2.cvtColor(data.astronaut(),cv2.COLOR_RGB2BGR),(600,600))
    video=cv2.VideoWriter(path,cv2.VideoWriter_fourcc(*"mp4v"),15,(1280,720))
    for i in range(60):
        img=np.full((720,1280,3),40 if i<30 else 210,np.uint8)
        if i<30:
            img[60:660,i:i+600]=face
            img[60:660,680-i:1280-i]=cv2.flip(face,1)
        video.write(img)
    video.release()
    result=reframe_clip(path,mode="scene",quality="720p")
    assert "1 split" in result["note"], result

def test_scene_gameplay(tmp_path):
    from test_reframer import _make_cam_video
    path=str(tmp_path/"overlay.mp4")
    _make_cam_video(path)
    result=reframe_clip(path,mode="scene",stack_game="fit",quality="720p")
    assert result["mode_used"]=="stack",result
