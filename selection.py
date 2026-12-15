"""Select non-overlapping excerpts with speech-aware boundaries."""
from bisect import bisect_left, bisect_right
import re
from analyzer import parse_time


def timestamp(t):
    m, ms = divmod(round(t*1000),60000)
    return f"{m:02d}:{ms/1000:06.3f}"


def select(words, candidates, count, low, high, duration, brief="", padding=.15, fill=True):
    if not words:
        return []
    cuts = {0:"start"}
    for i in range(1,len(words)):
        if re.search(r"""[.!?।。！？]["'”’)]*$""",words[i-1][2]):
            cuts[i] = "sentence"
        elif words[i][0]-words[i-1][1] >= .32:
            cuts[i] = "pause"
    cuts[len(words)] = "last cue"
    # Unpunctuated auto-captions sometimes have no measurable gaps.
    for left,right in zip(list(cuts),list(cuts)[1:]):
        if words[right-1][1]-words[left][0] > high:
            for k in range(left+1,right):
                cuts[k] = "word"
    ids = sorted(cuts)
    starts = [max(0,words[i][0]-min(padding,.15,max(0,words[i][0]-words[i-1][1])/2 if i else .15))
              for i in ids[:-1]]
    ends = [min(duration or float("inf"),words[i-1][1]+min(padding,.2,max(0,words[i][0]-words[i-1][1])/2 if i<len(words) else .2))
            for i in ids[1:]]
    chosen = []
    def available(a,b):
        return all(b<=x or a>=y for x,y,_ in chosen)

    def options(idx,ideal):
        a = starts[idx]
        lo = bisect_left(ends,a+low-1e-7,idx)
        hi = bisect_right(ends,a+high+1e-7,lo)
        if lo>=hi:
            return []
        mid = bisect_left(ends,ideal,lo,hi)
        return sorted(set([lo,hi-1,*range(max(lo,mid-4),min(hi,mid+4))]),
                      key=lambda j:abs(ends[j]-ideal)+(12 if cuts[ids[j+1]]=="word" else 0))

    def save(i,j,clip):
        a,b = starts[i],ends[j]
        chosen.append((a,b,dict(clip,start_time=timestamp(a),end_time=timestamp(b),
                                  start_boundary=cuts[ids[i]],boundary=cuts[ids[j+1]],rank=len(chosen)+1)))

    for c in candidates:
        if len(chosen)>=count:
            break
        start,end = parse_time(c["start_time"]),parse_time(c["end_time"])
        choices = []
        for i in range(bisect_left(starts,start-15),bisect_right(starts,start+12)):
            for j in options(i,end):
                a,b = starts[i], ends[j]
                if abs(b-end)<=max(18,high*.25) and available(a,b) and min(b,end)-max(a,start) >= .5*(end-start):
                    score = abs(a-start)+abs(b-end)+(4 if b<end-.4 else 0)
                    score += 10*sum(cuts[k]=="word" for k in (ids[i],ids[j+1]))
                    choices.append((score,i,j))
        if choices:
            _,i,j = min(choices)
            save(i,j,dict(c,selection="AI"))

    if fill and len(chosen)<count:
        terms = set(re.findall(r"[^\W\d_]{4,}",brief.lower()))-set(
            "extract clips clip shorts short minute minutes mins second seconds video from this about best quality vertical landscape horizontal make want highlights give".split())
        pool = []
        last = -100
        for i,a in enumerate(starts):
            if a-last < min(2,low/3) and cuts[ids[i]]=="word":
                continue
            last = a
            for j in options(i,a+min((low+high)/2,max(low,(ends[-1]-starts[0])/count))):
                b = ends[j]
                excerpt = words[ids[i]:ids[j+1]]
                if len(excerpt)<3 or any(y[0]-x[1]>max(6,low/2) for x,y in zip(excerpt,excerpt[1:])):
                    continue
                text = " ".join(w[2] for w in excerpt)
                matches = len(terms.intersection(re.findall(r"\w+",text.lower())))
                score = 10*matches+2*("?" in text)+("!" in text)+min(2,len(excerpt)/(b-a))
                score -= .1*abs((b-a)-min((low+high)/2,max(low,(ends[-1]-starts[0])/count)))/high
                score -= 6*sum(cuts[k]=="word" for k in (ids[i],ids[j+1]))
                pool.append((-score,i,j,matches))
        for _,i,j,matches in sorted(pool):
            if len(chosen)>=count:
                break
            if available(starts[i],ends[j]):
                hook = " ".join(w[2] for w in words[ids[i]:min(ids[j+1],ids[i]+10)])
                save(i,j,dict(title=hook[:48],hook=hook,selection="local",topic_matches=matches,
                              description=hook,hashtags=[],suggested_caption=hook))
    return [clip for _,_,clip in chosen]
