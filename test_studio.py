from studio_server import build_args,Handler,ThreadingHTTPServer
import studio_server as server
from threading import Thread
import http.client
import pytest


def test_studio_command():
    cmd=build_args({"request":"10 shorts","quality":"720p","full":True,"engine":"local"},
                   "https://youtu.be/abc",False)
    assert "--no-upload" in cmd and "--upload" not in cmd
    assert "--request=10 shorts" in cmd and "--local" in cmd and "--no-heatmap" in cmd
    with pytest.raises(ValueError):
        build_args({}, "https://example.org/watch", False)
    with pytest.raises(ValueError):
        build_args({"quality":"bogus"}, "https://youtu.be/abc", False)
    cmd=build_args({"language":"hi","engine":"ai"},"test.mp4",True)
    assert "--caption-only" in cmd and "hi" in cmd and "--ai-only" not in cmd


def test_library_range(tmp_path,monkeypatch):
    monkeypatch.setattr(server,"OUTPUT",tmp_path)
    (tmp_path/"clip.mp4").write_bytes(b"0123456789")
    with ThreadingHTTPServer(("127.0.0.1",0),Handler) as httpd:
        Thread(target=httpd.serve_forever,daemon=True).start()
        try:
            c=http.client.HTTPConnection("127.0.0.1",httpd.server_port,timeout=3)
            c.request("GET","/media/clip.mp4",headers={"Range":"bytes=2-4"})
            res=c.getresponse()
            assert res.status==206 and res.read()==b"234"
            c.request("GET","/config.json")
            assert c.getresponse().status==404
            c.request("POST","/api/run",headers={"Origin":"https://example.com","X-Clipper":"studio"})
            assert c.getresponse().status==403
        finally:
            httpd.shutdown()
