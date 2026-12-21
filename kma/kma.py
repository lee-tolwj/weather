# 기상청 단기예보 조회서비스(공공데이터포털) -> kma.json
# 키는 환경변수 KMA_KEY (GitHub Secret). 코드/저장소에 키를 쓰지 않는다.
import os, json, math, sys, time, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

KEY = os.environ["KMA_KEY"].strip()
KST = timezone(timedelta(hours=9))
HOST = "apis.data.go.kr/1360000/VilageFcstInfoService_2.0/"
DEADLINE = time.time() + 240  # 전체 최대 4분. 넘으면 받은 것만 저장

def grid(lat, lon):  # 위경도 -> 기상청 격자(nx, ny)
    RE, GRID, S1, S2, OL, OA, XO, YO = 6371.00877, 5.0, 30.0, 60.0, 126.0, 38.0, 43, 136
    d = math.pi / 180
    re = RE / GRID
    s1, s2, ol, oa = S1*d, S2*d, OL*d, OA*d
    sn = math.log(math.cos(s1)/math.cos(s2)) / math.log(math.tan(math.pi*.25+s2*.5)/math.tan(math.pi*.25+s1*.5))
    sf = math.tan(math.pi*.25+s1*.5)**sn * math.cos(s1) / sn
    ro = re*sf / math.tan(math.pi*.25+oa*.5)**sn
    ra = re*sf / math.tan(math.pi*.25+lat*d*.5)**sn
    th = lon*d - ol
    th = (th + 2*math.pi) % (2*math.pi) if th < -math.pi else th
    th = th - 2*math.pi if th > math.pi else th
    th *= sn
    return int(ra*math.sin(th)+XO+.5), int(ro-ra*math.cos(th)+YO+.5)

def call(op, **q):
    qs = "?serviceKey=" + KEY + "&" + urllib.parse.urlencode(
        dict(pageNo=1, dataType="JSON", **q))
    last = None
    for scheme in ("https://", "http://"):
        left = DEADLINE - time.time()
        if left < 5:
            last = "시간 초과(전체 제한)"
            break
        try:
            with urllib.request.urlopen(scheme + HOST + op + qs, timeout=min(20, left)) as r:
                j = json.loads(r.read().decode("utf-8"))
            h = j["response"]["header"]
            if h["resultCode"] != "00":
                raise RuntimeError(op + " " + h["resultCode"] + " " + h["resultMsg"])
            return j["response"]["body"]["items"]["item"]
        except Exception as e:
            last = e
    print("실패:", op, str(last).replace(KEY, "***"), file=sys.stderr, flush=True)
    return None

now = datetime.now(KST)
# 초단기실황: 매시 40분 이후 제공
t = now - timedelta(minutes=45)
ncst_d, ncst_t = t.strftime("%Y%m%d"), t.strftime("%H00")
# 단기예보: 02,05,08,11,14,17,20,23시 발표, 10분 후 제공
t = now - timedelta(minutes=15)
bases = [2,5,8,11,14,17,20,23]
cand = [b for b in bases if b <= t.hour]
if cand:
    fc_d, fc_h = t.strftime("%Y%m%d"), cand[-1]
else:
    y = t - timedelta(days=1)
    fc_d, fc_h = y.strftime("%Y%m%d"), 23
fc_t = "%02d00" % fc_h

places = json.load(open("kma/places.json", encoding="utf-8"))
def one(p):
    nx, ny = grid(p["lat"], p["lon"])
    r = dict(p, nx=nx, ny=ny, now=None, hourly={}, daily={})
    a = call("getUltraSrtNcst", base_date=ncst_d, base_time=ncst_t, nx=nx, ny=ny, numOfRows=20)
    if a:
        r["now"] = {x["category"]: x["obsrValue"] for x in a}
        r["nowTime"] = ncst_d + ncst_t
    b = call("getVilageFcst", base_date=fc_d, base_time=fc_t, nx=nx, ny=ny, numOfRows=1000)
    if b:
        for x in b:
            k = x["fcstDate"][:4]+"-"+x["fcstDate"][4:6]+"-"+x["fcstDate"][6:]
            c, v = x["category"], x["fcstValue"]
            if c in ("TMN", "TMX"):
                r["daily"].setdefault(k, {})[c] = float(v)
            else:
                r["hourly"].setdefault(k+"T"+x["fcstTime"][:2]+":00", {})[c] = v
        r["fcBase"] = fc_d + fc_t
    # 오늘의 최저/최고(TMN/TMX)는 02시 발표에만 있어서, 이후 시간에는 02시 자료를 따로 받는다
    today_s = now.strftime("%Y-%m-%d")
    if (now.hour, now.minute) >= (2, 15) and "TMN" not in r["daily"].get(today_s, {}):
        c = call("getVilageFcst", base_date=now.strftime("%Y%m%d"), base_time="0200", nx=nx, ny=ny, numOfRows=1000)
        for x in c or []:
            if x["category"] in ("TMN", "TMX") and x["fcstDate"] == now.strftime("%Y%m%d"):
                r["daily"].setdefault(today_s, {})[x["category"]] = float(x["fcstValue"])
    print(p["name"], "현재", bool(a), "예보", bool(b), flush=True)
    return r

with ThreadPoolExecutor(max_workers=4) as ex:
    out = list(ex.map(one, places))
ok = sum(1 for r in out if r["now"] or r["hourly"])

if ok == 0:
    sys.exit("모든 지역 실패 - 키/활용신청 확인 필요")
os.makedirs("out", exist_ok=True)
json.dump({"updated": now.isoformat(timespec="minutes"), "places": out},
          open("out/kma.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print("완료", ok, "/", len(places))
