# Running the demo

One procedure, in this order. **It needs no internet.**

```powershell
docker compose up -d
```

Then open **`http://localhost:8080`**, choose or drop an X-ray and press **Analyze**. The
command returns only once the API is healthy, so the page is usable straight away; a start with
the images already built took 12 seconds. The API warms the model up at startup, so the first
upload is not the slow one. Measured on this laptop's CPU, upload plus analyze plus Grad-CAM
over HTTP: **539 ms** for the first request and **460-540 ms** afterwards, of which 95-170 ms
is the model itself. Detection adds about 81 ms.

All three published ports are bound to `127.0.0.1`, so nothing is reachable from the network
the laptop is on. Verified from the laptop's own LAN address: 8080, 8000 and 5432 all
unreachable, while `localhost:8080` still answers.

## If Docker will not start

The API and the page run on the host against a file database, with no PostgreSQL and no
containers. Two terminals, both in the repository root:

```powershell
$env:DATABASE_URL="sqlite:///./data/demo.db"; .venv\Scripts\python -m uvicorn app.main:app --app-dir backend --port 8000
```

```powershell
npm --prefix frontend run dev
```

Then open `http://localhost:5173`. This needs `frontend/node_modules`, so run
`npm --prefix frontend install` once while there is internet. Everything works the same except
that history lives in `data/demo.db` instead of PostgreSQL, and the detector only loads if
`ultralytics` is installed in the virtualenv.

## Offline is verified, not assumed

The image was run on a Docker network marked `internal`, where DNS fails and
`download.pytorch.org` is unreachable; the model still loaded and returned the same probability
to four decimal places. Nothing is downloaded at startup: the backbone is built with
`weights=None` and the trained weights are mounted from disk. The page carries its own fonts:
across a full run of the six images below, the browser made no request to any address other
than `localhost:8080`.

## Suggested demo images

All from the **test** split, so the model has never trained on these images. For some of them another
view of the same body part is in training ([REPORT.md](REPORT.md), section 2). Copied to `outputs/demo/`,
which is git-ignored: **no radiograph is committed to this repository.** The probabilities are
what the running API actually returns; the page rounds them and shows the extremes as `>99%`
and `<1%`.

| file | p | the app says | truth | worth saying |
|---|---|---|---|---|
| `IMG0001867.jpg` | 0.9936 | fracture | fractured | leg, with metal hardware; the clearest case |
| `IMG0001959.jpg` | 0.0001 | no fracture | healthy | the other extreme, no hesitation |
| `IMG0002620.jpg` | 0.1625 | **needs doctor review** | fractured | a shoulder it is unsure about, and it is right to be |
| `IMG0002136.jpg` | 0.1787 | **needs doctor review** | healthy | same uncertainty, opposite truth: the band is not a hidden verdict |
| `IMG0003012.jpg` | 0.8147 | fracture | **healthy** | **a confident false alarm**; show this one |
| `IMG0002617.jpg` | 0.0018 | no fracture | **fractured** | **a confident miss**, one of only 2 in 608 |

The last two are the honest part of the demo. The fifth is the failure mode the model has most
of (26 false alarms on test); the sixth is the rare and more serious one.

### Images where the detector also draws a box

Test-split hand radiographs with no metal hardware, where the detector finds the annotated
fracture and the classifier is confident. Useful when the point being shown is localisation
rather than the verdict.

| file | classifier p | boxes | detector conf | IoU vs annotation |
|---|---|---|---|---|
| `IMG0004207.jpg` | 0.8320 | 1 | 0.702 | 0.691 |
| `IMG0003093.jpg` | 0.8745 | 1 | 0.605 | 0.524 |
| `IMG0002411.jpg` | 0.7158 | 1 | 0.636 | 0.891 |
| `IMG0002363.jpg` | 0.5149 | 1 | 0.595 | 0.849 |

`IMG0002363` is 2304×2880, so it survives a projector; the others are 373×454. Images that draw
several boxes were left out of this list, because a cluster reads as uncertainty.

Worth knowing before the demo: of the 54 fractured hand radiographs in the test split without
hardware, **20 get no box at all**, including ones the classifier is sure about (`IMG0001739`
scores 0.9448 and the detector draws nothing). The page says a box is an indication and its
absence does not rule out a fracture, which is the honest framing.

## The example pictures on the home page

The home page shows a hand X-ray, a heatmap and a detector box. These are FracAtlas radiographs, so
they are not in the repository, and a fresh clone shows short notes in their place. To create them,
put FracAtlas in `data/raw/FracAtlas/` ([DATASET.md](DATASET.md)) and the trained models in
`ml/models/`, then run this from the repository root:

```powershell
foreach ($id in "IMG0002181", "IMG0002363") {
  .venv\Scripts\yolo predict model=ml/models/yolo/yolo11n-640/weights/best.pt source="data/raw/FracAtlas/images/Fractured/$id.jpg" imgsz=640 conf=0.364 device=cpu save_txt=True save_conf=True project="$PWD/outputs" name=intro exist_ok=True
}
.venv\Scripts\python frontend/scripts/make_intro_images.py --detection outputs/intro/labels/IMG0002181.txt --hero-detection outputs/intro/labels/IMG0002363.txt
docker compose up -d --build web
```

The first command writes the detector's own boxes to `outputs/intro/labels/`. The script then runs
the classifier on test images and writes the pictures to `frontend/src/assets/intro/`, which is
git-ignored. It refuses any image that is not in the test split.

## Before the demo

- Clear the test rows from the history (there is no delete endpoint; `data/` holds a backup).
- `data/uploads/` grows with every analysis and nothing prunes it.
