"""ECMWF 원본(GRIB2)과 기상청 단기예보 격자를 받아 지도 이미지로 만듭니다."""
import functools, json, math, os, re, signal, tempfile, time, urllib.parse, urllib.request
from datetime import datetime, timedelta, timezone
import numpy as np
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from PIL import Image, ImageDraw

# 진행 상황이 로그에 바로 보이게 함
print = functools.partial(print, flush=True)

OUT = "site"
HOURS = 120
NOW = datetime.now(timezone.utc)
REGIONS = {"w": (-80, 80, -180, 180, 2048),   # 전 세계
           "a": (15, 55, 100, 160, 1800)}     # 동아시아(고해상도)
CITIES = [("서울",37.57,126.98),("부산",35.18,129.08),("제주",33.5,126.53),("평양",39.03,125.75),
          ("베이징",39.9,116.4),("상하이",31.23,121.47),("타이베이",25.03,121.56),("도쿄",35.68,139.69),
          ("오사카",34.69,135.5),("삿포로",43.06,141.35),("블라디보스토크",43.12,131.89),("방콕",13.75,100.5),
          ("런던",51.51,-0.13),("뉴욕",40.71,-74.01),("시드니",-33.87,151.21)]
LEVELS = [0.1, 1, 3, 7, 10, 20, 30, 50]
RAIN = [(70,160,235),(20,100,235),(0,190,170),(40,200,40),(235,220,0),(235,40,30),(200,0,170),(255,230,255)]
SNOW = [(215,215,250),(180,175,245),(150,135,235),(125,100,225),(105,70,205),(90,50,180),(70,30,150),(50,20,120)]


def read_grib(path):
    """{이름: 값} 으로 읽고, 북→남 / 서경180→동 순서의 격자로 맞춥니다."""
    import eccodes as ec
    out = {}
    with open(path, "rb") as f:
        while True:
            g = ec.codes_grib_new_from_file(f)
            if g is None:
                return out
            name = ec.codes_get(g, "shortName")
            kind = ec.codes_get(g, "stepType")
            ni, nj = ec.codes_get(g, "Ni"), ec.codes_get(g, "Nj")
            a = ec.codes_get_values(g).reshape(nj, ni).astype("float32")
            if ec.codes_get(g, "jScansPositively"):
                a = a[::-1]
            lon0 = ec.codes_get(g, "longitudeOfFirstGridPointInDegrees")
            first = int(round(((-180 - lon0) % 360) / (360 / ni)))
            a = np.roll(a, -first, axis=1)
            units = ec.codes_get(g, "units")
            ec.codes_release(g)
            if name == "tp" and units == "m":
                a = a * 1000
            # 같은 변수가 순간값·평균값 두 가지면 순간값을 사용
            if name not in out or kind == "instant":
                out[name] = a


def sample(a, lats, lons):
    """격자값을 원하는 위도·경도로 보간"""
    nj, ni = a.shape
    y = np.clip((90 - lats) / 180 * (nj - 1), 0, nj - 1.001)
    x = ((lons + 180) % 360) / 360 * ni
    j, i = y.astype(int), x.astype(int) % ni
    fy, fx = (y - j)[:, None], (x - np.floor(x))[None, :]
    i2 = (i + 1) % ni
    top = a[j][:, i] * (1 - fx) + a[j][:, i2] * fx
    bot = a[j + 1][:, i] * (1 - fx) + a[j + 1][:, i2] * fx
    return top * (1 - fy) + bot * fy


def render(rain, snow, cape, region, path):
    s, n, w, e, width = REGIONS[region]
    merc = lambda lat: math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))
    top, bottom = merc(n), merc(s)
    height = int(width * (top - bottom) / math.radians(e - w))
    ys = top + (bottom - top) * (np.arange(height) + 0.5) / height
    lats = np.degrees(2 * np.arctan(np.exp(ys)) - math.pi / 2)
    lons = w + (e - w) * (np.arange(width) + 0.5) / width
    v = sample(rain, lats, lons)
    is_snow = sample(snow, lats, lons) > 0.5
    img = np.zeros((height, width, 4), dtype=np.uint8)
    for c in range(3):
        img[..., c] = np.where(is_snow, np.interp(v, LEVELS, [p[c] for p in SNOW]),
                               np.interp(v, LEVELS, [p[c] for p in RAIN]))
    img[..., 3] = np.where(v >= 0.1, np.clip(150 + v * 50, 0, 225), 0)
    pic = Image.fromarray(img, "RGBA")
    if cape is not None:   # 번개 표시: 불안정도가 크고 비가 오는 곳
        storm = (sample(cape, lats, lons) >= 800) & (v >= 1)
        draw = ImageDraw.Draw(pic)
        step = 28
        for row, y in enumerate(range(step // 2, height, step)):
            for x in range(step // 2 + (row % 2) * step // 2, width, step):
                if storm[y, x]:
                    bolt = [(x+2,y-9),(x-5,y+1),(x-1,y+1),(x-3,y+9),(x+5,y-2),(x+1,y-2)]
                    draw.polygon(bolt, fill=(255,235,40,255), outline=(60,50,0,255))
    pic.quantize(255, method=Image.Quantize.FASTOCTREE).save(path, compress_level=6)


def save_frame(model, key, when, rain, snow, cape, u, v, t2):
    folder = f"{OUT}/data/{model['name']}"
    os.makedirs(folder, exist_ok=True)
    for region in REGIONS:   # 여러 장을 동시에 그림
        job = POOL.submit(render, rain, snow, cape, region, f"{folder}/{key}_{region}.png")
        JOBS.append(job)
    while len(JOBS) > 8:   # 메모리가 넘치지 않게 기다림
        JOBS.pop(0).result()
    with open(f"{folder}/{key}_wind.json", "w") as f:   # 2.5도 간격 바람
        json.dump({"u": np.rint(u[::10, ::10]).astype(int).tolist(),
                   "v": np.rint(v[::10, ::10]).astype(int).tolist()}, f, separators=(",", ":"))
    for (name, lat, lon), series in zip(CITIES, model["temps"]):
        value = sample(t2, np.array([lat]), np.array([lon]))[0, 0]
        series.append(round(float(value) - 273.15))
    model["frames"].append({"t": int(when.timestamp() * 1000), "id": key})


POOL, JOBS = None, []


def new_model(name):
    return {"name": name, "frames": [], "temps": [[] for _ in CITIES]}


# ---------- 기상청 단기예보 격자 (5km, 1시간 간격, 한국 주변) ----------
# 인증키는 Cloudflare Worker에만 있고, 여기서는 Worker를 거쳐 받음
WORKER = "https://kma-live.leetolwj.workers.dev/"
KST = timezone(timedelta(hours=9))
PAUSE = 20
NX, NY = 149, 253
KMA_AREA = (31.4, 43.6, 123.0, 133.2, 1000)   # 남, 북, 서, 동, 그림 너비
KMA_VARS = ["TMP", "PCP", "PTY", "SKY", "REH", "SNO", "UUU", "VVV"]


def worker(query, timeout=40):
    req = urllib.request.Request(WORKER + "?" + urllib.parse.urlencode(query),
                                 headers={"User-Agent": "Mozilla/5.0 weather-map"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def kma_grid(var, base, when, tries=3):
    """값 하나를 (남→북, 서→동) 격자로. 자료가 없는 곳은 nan"""
    last = None
    for attempt in range(tries):
        try:
            text = worker({"grd": var, "tmfc": f"{base:%Y%m%d%H}", "tmef": f"{when:%Y%m%d%H}"})
            body = "\n".join(l for l in text.splitlines() if not l.startswith("#"))
            values = re.findall(r"-?\d+(?:\.\d+)?", body)
            if len(values) != NX * NY:
                raise ValueError(f"값 {len(values)}개: {text[:150]!r}")
            a = np.array(values, dtype="float32").reshape(NY, NX)
            a[a <= -90] = np.nan
            return a
        except Exception as error:
            last = error
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"{var} {when:%d일 %H시}: {last!r}")


def kma_xy(lat, lon):
    """위도·경도 -> 격자 위치(0부터, 소수)"""
    d = math.pi / 180
    re_, s1, s2 = 6371.00877 / 5.0, 30 * d, 60 * d
    tan = lambda x: np.tan(math.pi / 4 + x / 2)
    sn = math.log(math.cos(s1) / math.cos(s2)) / math.log(tan(s2) / tan(s1))
    sf = tan(s1) ** sn * math.cos(s1) / sn
    ro = re_ * sf / tan(38 * d) ** sn
    ra = re_ * sf / tan(np.asarray(lat) * d) ** sn
    th = (np.asarray(lon) - 126) * d * sn
    return ra * np.sin(th) + 42, ro - ra * np.cos(th) + 135


def kma_sample(a, x, y):
    """격자 사이를 보간. 밖이거나 자료가 없으면 nan"""
    inside = (x >= 0) & (x <= NX - 1) & (y >= 0) & (y <= NY - 1)
    cx, cy = np.clip(x, 0, NX - 1.001), np.clip(y, 0, NY - 1.001)
    i, j = cx.astype(int), cy.astype(int)
    fx, fy = cx - i, cy - j
    v = (a[j, i] * (1 - fx) + a[j, i + 1] * fx) * (1 - fy) + (a[j + 1, i] * (1 - fx) + a[j + 1, i + 1] * fx) * fy
    return np.where(inside, v, np.nan)


def kma_render(rain, snow, path):
    s, n, w, e, width = KMA_AREA
    merc = lambda lat: math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))
    top, bottom = merc(n), merc(s)
    height = int(width * (top - bottom) / math.radians(e - w))
    ys = top + (bottom - top) * (np.arange(height) + 0.5) / height
    lats = np.degrees(2 * np.arctan(np.exp(ys)) - math.pi / 2)
    lons = w + (e - w) * (np.arange(width) + 0.5) / width
    x, y = kma_xy(lats[:, None], lons[None, :])
    v = np.nan_to_num(kma_sample(rain, x, y))
    wet = kma_sample((rain > 0).astype("float32"), x, y)   # 눈구름 가장자리가 비 색으로 칠해지지 않게 비율로 판단
    is_snow = np.nan_to_num(kma_sample(snow, x, y)) > 0.5 * np.nan_to_num(wet)
    img = np.zeros((height, width, 4), dtype=np.uint8)
    for c in range(3):
        img[..., c] = np.where(is_snow, np.interp(v, LEVELS, [p[c] for p in SNOW]),
                               np.interp(v, LEVELS, [p[c] for p in RAIN]))
    img[..., 3] = np.where(v >= 0.1, np.clip(150 + v * 50, 0, 225), 0)
    Image.fromarray(img, "RGBA").quantize(255, method=Image.Quantize.FASTOCTREE).save(path, compress_level=6)


def ints(a, scale=1):
    """json에 넣을 정수 목록. 자료가 없으면 -999"""
    return np.where(np.isnan(a), -999, np.rint(np.nan_to_num(a) * scale)).astype(int).ravel().tolist()


def kma_upside_down(grid, when):
    """격자가 남→북 순서가 맞는지 같은 시각의 동네예보와 비교"""
    diff = [0, 0]
    for lat, lon in ((37.57, 126.98), (35.18, 129.05), (33.45, 126.55), (37.75, 128.88)):
        point = json.loads(worker({"fc": 1, "lat": lat, "lon": lon}))["hourly"].get(f"{when:%Y-%m-%dT%H}:00")
        if point:
            for n, g in enumerate((grid, grid[::-1])):
                x, y = kma_xy(lat, lon)
                v = g[int(y + .5), int(x + .5)]
                diff[n] += 50 if np.isnan(v) else abs(float(v) - float(point["TMP"]))
    print("KMA 방향 확인: 차이", diff)
    return diff[1] + 3 < diff[0]


def build_kma(tmp):
    now = NOW.astimezone(KST).replace(minute=0, second=0, microsecond=0)
    base = (NOW.astimezone(KST) - timedelta(minutes=20)).replace(minute=0, second=0, microsecond=0)
    base -= timedelta(hours=(base.hour - 2) % 3)
    for back in range(4):   # 가장 최근 발표부터 확인
        first = max(now, base + timedelta(hours=1))
        try:
            probe = kma_grid("TMP", base, first)
            break
        except Exception as error:
            print("KMA", base, "아직 없음:", error)
            base -= timedelta(hours=3)
    else:
        raise RuntimeError("기상청 격자를 받지 못했습니다")
    try:
        flip = kma_upside_down(probe, first)
    except Exception as error:
        print("KMA 방향 확인을 건너뜀:", repr(error))
        flip = False

    # 그 뒤 하루(연장기간)는 강수량·눈이 실제 양이 아닌 코드값이라 쓰지 않음
    end = base.replace(hour=0) + timedelta(days=4 if base.hour >= 17 else 3)
    first = max(now - timedelta(hours=2), base + timedelta(hours=1))   # 3시간 합계용으로 2시간 전부터
    whens = [first + timedelta(hours=h) for h in range(int((end - first).total_seconds() // 3600))]
    folder = f"{OUT}/data/kma"
    os.makedirs(folder, exist_ok=True)
    model = {"name": "kma", "frames": [], "temps": [[] for _ in CITIES]}
    s, n, w, e, _ = KMA_AREA
    lats, lons = np.arange(s, n, 0.25), np.arange(w, e, 0.25)   # 바람은 0.25도 간격
    wx, wy = kma_xy(lats[:, None], lons[None, :])
    rains, snows, missed = {}, {}, 0

    # 값마다 따로 받고, 실패한 것만 모아 점점 천천히 다시 받음
    got = {}
    todo = [(when, var) for when in whens for var in KMA_VARS]
    stop = time.time() + 50 * 60

    def fetch(item):
        if time.time() > stop:
            return
        try:
            got[item] = kma_grid(item[1], base, item[0], tries=1)
        except Exception:
            pass
        if len(got) and len(got) % 100 == 0:
            print(f"KMA 받는 중 {len(got)}/{len(whens) * len(KMA_VARS)}")

    for workers in (6, 4, 3, 2, 2):
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(fetch, todo))
        todo = [item for item in todo if item not in got]
        if not todo or time.time() > stop:
            break
        print(f"KMA 못 받은 값 {len(todo)}개, 잠시 뒤 다시 받음")
        time.sleep(PAUSE)

    must = ("TMP", "PCP", "PTY", "SNO")   # 하늘·습도·바람은 빠져도 비·눈은 보여줌
    blank = np.full((NY, NX), np.nan, dtype="float32")
    for when in whens:
        lost = [k for k in must if (when, k) not in got]
        if lost or np.isnan(got[(when, "TMP")]).all():
            missed += 1
            print(f"KMA 빠짐: {when:%d일 %H시}", lost)
            continue
        d = {k: got.pop((when, k), blank).copy() for k in KMA_VARS}
        if flip:
            d = {k: a[::-1] for k, a in d.items()}
        land = ~np.isnan(d["TMP"])
        for k in ("PCP", "SNO"):   # 음수는 비·눈 없음으로 처리
            d[k] = np.where(land, np.maximum(np.nan_to_num(d[k]), 0), np.nan)
        rains[when], snows[when] = d["PCP"], d["SNO"]
        def last3(series):
            sums = [series.get(when - timedelta(hours=h)) for h in (0, 1, 2)]
            return None if any(g is None for g in sums) else ints(sum(sums), 10)
        # 눈은 강수량이 0으로 오므로 신적설로 색을 칠함 (눈 1cm를 물 1mm로 계산)
        rain, fresh, kind = (np.nan_to_num(d[k]) for k in ("PCP", "SNO", "PTY"))
        rain = np.where((kind == 2) | (kind == 3), np.maximum(rain, fresh), rain)
        rain = np.where(kind > 0, np.maximum(rain, 0.1), rain)
        key = f"{when:%d%H}"
        JOBS.append(POOL.submit(kma_render, rain, (d["PTY"] == 3).astype("float32"), f"{folder}/{key}_k.png"))
        u, v = np.nan_to_num(kma_sample(d["UUU"], wx, wy)), np.nan_to_num(kma_sample(d["VVV"], wx, wy))
        with open(f"{folder}/{key}_wind.json", "w") as f:
            json.dump({"lat0": s, "lon0": w, "step": 0.25, "u": np.round(u, 1).tolist(), "v": np.round(v, 1).tolist()},
                      f, separators=(",", ":"))
        with open(f"{folder}/{key}_grid.json", "w") as f:   # + 위치와 지역 이름에 쓰는 값
            json.dump({"t": ints(d["TMP"], 10), "r": ints(d["PCP"], 10), "r3": last3(rains), "s3": last3(snows),
                       "p": ints(d["PTY"]), "k": ints(d["SKY"]), "h": ints(d["REH"]), "s": ints(d["SNO"], 10),
                       "u": ints(d["UUU"], 10), "v": ints(d["VVV"], 10)}, f, separators=(",", ":"))
        for (name, lat, lon), series in zip(CITIES, model["temps"]):
            x, y = kma_xy(lat, lon)
            t = float(d["TMP"][int(y + .5), int(x + .5)]) if 0 <= x < NX - 1 and 0 <= y < NY - 1 else math.nan
            series.append(None if math.isnan(t) else round(t))
        model["frames"].append({"t": int(when.timestamp() * 1000), "id": key})
        if len(model["frames"]) % 12 == 0:
            print(f"KMA {len(model['frames'])}/{len(whens)}")
    if len(model["frames"]) < 12:
        raise RuntimeError(f"받은 시간이 너무 적음: {len(model['frames'])}/{len(whens)}")
    print("KMA 받은 시간", len(model["frames"]), "빠진 시간", missed)
    model["run"] = f"{base.day}일 {base.hour}시"
    return model


# ---------- ECMWF (Open Data, 3시간 간격) ----------
# 같은 ECMWF 원본을 제공하는 곳들. 한 곳이 바쁘면(503) 다음 곳에서 받음
SOURCES = ["azure", "google", "ecmwf", "aws"]
LIMIT = 180   # 한 곳에서 파일 하나를 받는 최대 시간(초)


class TooSlow(BaseException):
    """내려받기가 멈춘 경우. 라이브러리의 자체 재시도에 잡히지 않게 BaseException 사용"""


def too_slow(*_):
    raise TooSlow(f"{LIMIT}초 넘게 걸림")


def ecmwf_client(source):
    from ecmwf.opendata import Client
    try:   # 기본값(2분 간격 500번)은 너무 길어서 줄임
        return Client(source=source, maximum_retries=2, retry_after=10)
    except TypeError:
        return Client(source=source)


def from_any_source(action):
    """되는 곳을 찾을 때까지 차례로 시도. 성공한 곳은 다음에도 먼저 사용"""
    signal.signal(signal.SIGALRM, too_slow)
    last = None
    for turn in range(2):
        for source in list(SOURCES):
            try:
                signal.alarm(LIMIT)
                result = action(ecmwf_client(source))
                signal.alarm(0)
                SOURCES.remove(source)
                SOURCES.insert(0, source)
                return result
            except (Exception, TooSlow) as error:
                signal.alarm(0)
                last = error
                print("ECMWF", source, "실패, 다음 곳으로:", repr(error)[:200])
        time.sleep(30)
    raise RuntimeError(f"모든 ECMWF 서버에서 받지 못했습니다: {last!r}")


def build_ecmwf(tmp):
    run = from_any_source(
        lambda c: c.latest(type="fc", step=144, param="tp")).replace(tzinfo=timezone.utc)
    offset = int((NOW - run).total_seconds() // 3600)
    steps = [s for s in range(0, 145, 3) if offset - 3 <= s <= offset + HOURS]

    def fetch(step, params):
        path = f"{tmp}/ec.grib2"
        def get(client):
            if os.path.exists(path):   # 받다 만 파일은 지우고 새로 받음
                os.remove(path)
            client.retrieve(date=run.strftime("%Y%m%d"), time=run.hour, type="fc",
                            step=step, param=params, target=path)
            return read_grib(path)

        return from_any_source(get)

    model = new_model("ecmwf")
    before = fetch(steps[0] - 3, ["tp"])["tp"] if steps[0] else None
    for step in steps:
        d = fetch(step, ["tp", "10u", "10v", "2t", "ptype"])
        rain = np.zeros_like(d["tp"]) if before is None else np.maximum(d["tp"] - before, 0) / 3
        before = d["tp"]
        try:
            cape = fetch(step, ["mucape"])["mucape"]
        except Exception as error:
            print("ECMWF CAPE 없음:", error)
            cape = None
        snow = np.isin(np.rint(d["ptype"]), [5, 6]).astype("float32")
        save_frame(model, f"{step:03d}", run + timedelta(hours=step), rain, snow, cape,
                   d["10u"], d["10v"], d["2t"])
        print(f"ECMWF {steps.index(step) + 1}/{len(steps)}")
    model["run"] = f"{run:%m/%d %H}UTC"
    return model


def main():
    global POOL
    POOL = ProcessPoolExecutor(max_workers=os.cpu_count())
    started = time.time()
    models = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, build in (("ecmwf", build_ecmwf), ("kma", build_kma)):
            try:
                print(name, "시작")
                models[name] = build(tmp)
                while JOBS:
                    JOBS.pop(0).result()
                print(name, "완료", int((time.time() - started) / 60), "분 경과")
            except Exception as error:
                JOBS.clear()
                print(name, "실패:", repr(error))
    if "ecmwf" not in models:   # 실패하면 이전 화면을 그대로 둠
        raise SystemExit("ECMWF 지도를 만들지 못했습니다")
    with open(f"{OUT}/data/meta.json", "w", encoding="utf-8") as f:
        json.dump({"made": int(NOW.timestamp() * 1000), "cities": CITIES, "models": models},
                  f, ensure_ascii=False)


if __name__ == "__main__":
    main()
