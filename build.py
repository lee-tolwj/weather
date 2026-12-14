"""ECMWF·GFS 원본(GRIB2)을 받아 지도 이미지로 만듭니다."""
import functools, json, math, os, signal, tempfile, time, urllib.parse, urllib.request
from datetime import datetime, timedelta, timezone
import numpy as np
from concurrent.futures import ProcessPoolExecutor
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


# ---------- GFS (NOAA NOMADS, 1시간 간격) ----------
def gfs_download(run, step, path):
    query = {"dir": f"/gfs.{run:%Y%m%d}/{run:%H}/atmos",
             "file": f"gfs.t{run:%H}z.pgrb2.0p25.f{step:03d}",
             "var_PRATE": "on", "var_CSNOW": "on", "var_CAPE": "on", "var_UGRD": "on",
             "var_VGRD": "on", "var_TMP": "on", "lev_surface": "on",
             "lev_10_m_above_ground": "on", "lev_2_m_above_ground": "on"}
    url = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl?" + urllib.parse.urlencode(query)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                body = r.read()
            if not body.startswith(b"GRIB"):
                raise IOError("GRIB 파일이 아닙니다")
            with open(path, "wb") as f:
                f.write(body)
            time.sleep(1)
            return
        except Exception:
            if attempt == 2:
                raise
            time.sleep(15)


def gfs_steps(offset):
    """GFS는 120시간까지 1시간 간격, 그 뒤는 3시간 간격으로만 파일이 있음"""
    end = offset + HOURS
    if end > 120:
        end = (end + 2) // 3 * 3
    return [s for s in range(offset, end + 1) if s <= 120 or s % 3 == 0]


def build_gfs(tmp):
    base = NOW.replace(hour=NOW.hour // 6 * 6, minute=0, second=0, microsecond=0)
    path = f"{tmp}/gfs.grib2"
    for back in range(5):   # 가장 최근에 끝까지 올라온 예보 찾기
        run = base - timedelta(hours=6 * back)
        offset = int((NOW - run).total_seconds() // 3600)
        try:
            gfs_download(run, gfs_steps(offset)[-1], path)
            break
        except Exception as error:
            print("GFS", run, "아직 없음:", error)
    else:
        raise RuntimeError("GFS 자료를 찾지 못했습니다")
    model = new_model("gfs")
    steps = gfs_steps(offset)
    for step in steps:
        gfs_download(run, step, path)
        d = read_grib(path)
        save_frame(model, f"{step:03d}", run + timedelta(hours=step), d["prate"] * 3600,
                   d["csnow"], d["cape"], d["10u"], d["10v"], d["2t"])
        print(f"GFS {steps.index(step) + 1}/{len(steps)}")
    model["run"] = f"{run:%m/%d %H}UTC"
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
        for name, build in (("ecmwf", build_ecmwf), ("gfs", build_gfs)):
            try:
                print(name, "시작")
                models[name] = build(tmp)
                while JOBS:
                    JOBS.pop(0).result()
                print(name, "완료", int((time.time() - started) / 60), "분 경과")
            except Exception as error:
                print(name, "실패:", repr(error))
    if len(models) < 2:   # 하나라도 실패하면 이전 화면을 그대로 둠
        raise SystemExit("일부 모델을 만들지 못했습니다")
    with open(f"{OUT}/data/meta.json", "w", encoding="utf-8") as f:
        json.dump({"made": int(NOW.timestamp() * 1000), "cities": CITIES, "models": models},
                  f, ensure_ascii=False)


if __name__ == "__main__":
    main()
