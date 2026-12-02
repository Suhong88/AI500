"""Image Studio: create images with GPT Image 2.6, GPT-5, Stability AI's models, or open-source Stable Diffusion, without code.

Used by "Image Creation App.ipynb" in this folder:   from image_studio import launch; launch()

Pick a model, write a prompt, look at the image, refine the prompt, and try again. Every image is saved in
images/my_images/ with a prompt log, and "Download all" gives you a zip of both for your report.
- GPT Image, GPT-5 and the Stability AI models run through their APIs (keys in the .env file in the parent folder).
- The two open-source models (SDXL and SD3 Medium, as in notebook 02) run on the GPU, one at a time, in low-memory
  mode. The course server's GPU is shared: click "Free the GPU" when you are done with them.
"""
import base64
import datetime
import getpass
import html
import os
import random
import re
import tempfile
import threading
import time
import zipfile
from pathlib import Path

# Gradio keeps files it serves in /tmp/gradio, which belongs to whoever used Gradio first on a shared server.
_user_tmp = Path(tempfile.gettempdir()) / f"gradio_{getpass.getuser()}"
_user_tmp.mkdir(parents=True, exist_ok=True)
os.environ["GRADIO_TEMP_DIR"] = str(_user_tmp)
os.environ.setdefault("USE_TF", "0")        # PyTorch only: a broken TensorFlow on the server cannot stop diffusers
os.environ.setdefault("USE_TORCH", "1")

import gradio as gr
import requests
from dotenv import load_dotenv

HERE = Path.cwd()
OUT = HERE / "images" / "my_images"
load_dotenv(dotenv_path=HERE.parent / ".env", override=True)
STABILITY = "https://api.stability.ai"

# ── the models ──
# kind: openai | stability (v2beta) | stability_v1 | local.  neg / seed: whether the model accepts them.
MODELS = {
    # GPT Image 2.6 is OpenAI's image model itself (#1 on the public leaderboards, Nov 2026); GPT-5 calls an image
    # model through its image tool and decides itself how to word the request. Measured 2026-11-20: about 3 cents a
    # new image, 5 cents a change, at medium quality, 10-20 s.
    "gpt_image": dict(label="GPT Image 2.6 (OpenAI): top-rated image model, best with words in images; about 3 to 5 cents "
                            "an image", kind="openai", image_model="gpt-image-2.6-sunburst", neg=False, seed=False),
    "gpt5": dict(label="GPT-5 (OpenAI): follows long prompts and text well; about 5 to 20 cents an image", kind="openai",
                 neg=False, seed=False),
    "ultra": dict(label="Stable Image Ultra (Stability API): highest quality; 8 credits", kind="stability",
                  path="generate/ultra", neg=True, seed=True),
    "core": dict(label="Stable Image Core (Stability API): fast and low cost; 3 credits", kind="stability",
                 path="generate/core", neg=True, seed=True),
    "sd35l": dict(label="SD 3.5 Large (Stability API): 6.5 credits", kind="stability", path="generate/sd3",
                  model="sd3.5-large", neg=True, seed=True),
    "sd35t": dict(label="SD 3.5 Large Turbo (Stability API): faster; 4 credits", kind="stability",
                  path="generate/sd3", model="sd3.5-large-turbo", neg=False, seed=True),
    "sd35m": dict(label="SD 3.5 Medium (Stability API): 3.5 credits", kind="stability", path="generate/sd3",
                  model="sd3.5-medium", neg=True, seed=True),
    "sdxl_api": dict(label="SDXL 1.0 (Stability API, as in notebook 01): under 1 credit", kind="stability_v1",
                     engine="stable-diffusion-xl-1024-v1-0", neg=True, seed=True),
    "sdxl_local": dict(label="SDXL (open source, on the GPU, as in notebook 02): free, about 2 to 3 minutes", kind="local",
                       repo="stabilityai/stable-diffusion-xl-base-1.0", neg=True, seed=True),
    "sd3_local": dict(label="SD3 Medium (open source, on the GPU, as in notebook 02): free, about 2 to 3 minutes; needs HF_TOKEN",
                      kind="local", repo="stabilityai/stable-diffusion-3-medium-diffusers", neg=True, seed=True),
}
for _k, _m in MODELS.items():
    _m["edit"] = _k != "core"            # every model but Stable Image Core can change an existing image
CHOICES = [(m["label"], k) for k, m in MODELS.items()]
SHAPES = {"Square": dict(openai="1024x1024", ratio="1:1", wh=(1024, 1024)),
          "Landscape": dict(openai="1536x1024", ratio="3:2", wh=(1216, 832)),
          "Portrait": dict(openai="1024x1536", ratio="2:3", wh=(832, 1216))}

HISTORY = []                         # one dict per image: n, model, prompt, negative, shape, seed, file, seconds, time
GPU = {"name": None, "pipe": None, "img": None}   # the open-source model loaded now (one at a time) + its image-to-image form
LOCK = threading.Lock()

REFINE_NOTE = ("**To refine your image:** (1) keep the **seed** (filled in for you) and improve the prompt, for a "
               "similar picture with your change; or (2) tick **Change the current image** to start from this picture "
               "(it tells you how to write the prompt for the model you chose). Click any image under *My images* to "
               "go back to it.")

TIPS = """**A good image prompt usually says:**
- **Subject:** who or what, doing what ("a red fox curled up asleep").
- **Setting:** where and when ("in a snowy pine forest at dawn").
- **Style:** photo, watercolor, 3D render, pencil sketch, poster, children's book illustration...
- **Lighting and color:** "soft golden light", "neon glow", "muted pastel colors".
- **Composition:** close-up, wide shot, view from above, centered, rule of thirds.
- **Mood and detail:** "cozy", "dramatic", "highly detailed", "minimalist".

**Refining, two ways:**
- *A new image from a better prompt.* Each image starts from random noise; the **seed** is the number that sets it. The
  app fills in the seed of your last image, so if you only change the prompt (for example add "two golden retrievers,
  wearing red bandanas"), you get a similar picture with your change. Set the seed to 0 for a completely new start.
- *Start from this picture.* Tick **Change the current image**. With **GPT Image or GPT-5**, describe only the change ("the white dog
  wears a red bandana"): it edits the picture and keeps the rest. The **Stability and open-source** models work
  differently: they redraw the picture, using the current one as a starting point. Describe the whole picture you want,
  including the change ("Two dogs sitting in front of a brick house on a snowy winter day"), and keep **How much the
  picture may change** at about 0.8; lower values keep the picture almost the same. Stable Image Core cannot start from
  a picture.

Change **one thing at a time** and compare, so you know what made the difference. Use the **negative prompt** for what to leave out
("blurry, extra fingers, text"). Words in the image are hard for most models; GPT Image handles them best.
Record what you changed and why: your report asks for it, and the prompt log keeps every attempt."""


def slug(s, n=40):
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")[:n] or "image"


def save_image(data, model_key, prompt):
    OUT.mkdir(parents=True, exist_ok=True)
    n = len(HISTORY) + 1
    f = OUT / f"{n:02d}_{model_key}_{slug(prompt)}_{datetime.datetime.now():%H%M%S}.png"
    f.write_bytes(data)
    return f, n


def source_png(src, wh=None):
    """The current image as PNG bytes, resized to the model's size when wh is given."""
    from PIL import Image
    import io
    im = Image.open(src).convert("RGB")
    if wh:
        im = im.resize(wh)
    buf = io.BytesIO(); im.save(buf, format="PNG")
    return buf.getvalue()


# ── one function per kind of model (src = the current image to change, or None to start over) ──
def gen_openai(m, prompt, shape, src=None):
    from openai import OpenAI
    client = OpenAI()
    if m.get("image_model"):                  # GPT Image: OpenAI's image API, called directly
        size = SHAPES[shape]["openai"]
        if src:
            r = client.images.edit(model=m["image_model"], image=("current.png", source_png(src), "image/png"),
                                   prompt=prompt + ". Keep everything else the same.", size=size, quality="medium")
        else:
            r = client.images.generate(model=m["image_model"], prompt=prompt, size=size, quality="medium")
        return base64.b64decode(r.data[0].b64_json)
    text = prompt
    if src:                                   # change this image: send it along with the request
        b64 = base64.b64encode(source_png(src)).decode()
        text = [{"role": "user", "content": [
            {"type": "input_text", "text": "Edit this image: " + prompt + ". Keep everything else the same."},
            {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"}]}]
    r = client.responses.create(model="gpt-5", input=text,
                                tools=[{"type": "image_generation", "size": SHAPES[shape]["openai"]}])
    images = [o.result for o in r.output if o.type == "image_generation_call"]
    if not images:
        text = getattr(r, "output_text", "") or "GPT-5 did not return an image."
        raise RuntimeError(f"No image: {text[:300]}")
    return base64.b64decode(images[0])


def stability_key():
    k = os.getenv("STABILITY_API_KEY")
    if not k:
        raise RuntimeError("No STABILITY_API_KEY in the .env file in the parent folder.")
    return k


def stability_error(r):
    try:
        msg = r.json()
        msg = msg.get("errors") or msg.get("message") or msg.get("name") or msg
    except ValueError:
        msg = r.text[:300]
    if r.status_code == 402:
        return "Your Stability AI account is out of credits. Add credits at platform.stability.ai, or try another model."
    if r.status_code == 403:
        return f"Stability AI declined this prompt (content moderation). Change the prompt and try again. ({msg})"
    return f"Stability AI error {r.status_code}: {msg}"


def gen_stability(m, prompt, negative, shape, seed, src=None, strength=0.5):
    data = {"prompt": prompt, "output_format": "png"}
    files = {"none": ""}
    if src:                                   # change the current image; it keeps its own shape
        files = {"image": ("current.png", source_png(src), "image/png")}
        data["strength"] = strength
        if m["path"] == "generate/sd3":
            data["mode"] = "image-to-image"
    else:
        data["aspect_ratio"] = SHAPES[shape]["ratio"]
    if m.get("model"):
        data["model"] = m["model"]
    if m["neg"] and negative.strip():
        data["negative_prompt"] = negative.strip()
    if seed:
        data["seed"] = int(seed)
    r = requests.post(f"{STABILITY}/v2beta/stable-image/{m['path']}", files=files, data=data, timeout=180,
                      headers={"Authorization": f"Bearer {stability_key()}", "Accept": "image/*"})
    if not r.ok:
        raise RuntimeError(stability_error(r))
    return r.content


def gen_stability_v1(m, prompt, negative, shape, seed, src=None, strength=0.5):
    w, h = SHAPES[shape]["wh"]
    if src:                                   # change the current image (as in notebook 01's image-to-image cell)
        data = {"init_image_mode": "IMAGE_STRENGTH", "image_strength": round(1 - strength, 2), "cfg_scale": 7,
                "samples": 1, "steps": 30, "text_prompts[0][text]": prompt, "text_prompts[0][weight]": 1}
        if negative.strip():
            data.update({"text_prompts[1][text]": negative.strip(), "text_prompts[1][weight]": -1})
        if seed:
            data["seed"] = int(seed)
        r = requests.post(f"{STABILITY}/v1/generation/{m['engine']}/image-to-image", data=data, timeout=180,
                          files={"init_image": ("current.png", source_png(src, (w, h)), "image/png")},
                          headers={"Authorization": f"Bearer {stability_key()}", "Accept": "application/json"})
        if not r.ok:
            raise RuntimeError(stability_error(r))
        return base64.b64decode(r.json()["artifacts"][0]["base64"])
    prompts = [{"text": prompt, "weight": 1}]
    if negative.strip():
        prompts.append({"text": negative.strip(), "weight": -1})
    body = {"text_prompts": prompts, "cfg_scale": 7, "width": w, "height": h, "samples": 1, "steps": 30}
    if seed:
        body["seed"] = int(seed)
    r = requests.post(f"{STABILITY}/v1/generation/{m['engine']}/text-to-image", json=body, timeout=180,
                      headers={"Authorization": f"Bearer {stability_key()}", "Accept": "application/json"})
    if not r.ok:
        raise RuntimeError(stability_error(r))
    return base64.b64decode(r.json()["artifacts"][0]["base64"])


def free_gpu():
    if GPU["pipe"] is not None:
        GPU["pipe"] = None; GPU["name"] = None; GPU["img"] = None
        import gc
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass


def gen_local(key, m, prompt, negative, shape, seed, progress, src=None, strength=0.5):
    try:
        import torch
    except ImportError:
        raise RuntimeError("PyTorch is not installed in this environment, so the open-source models cannot run. "
                           "Use one of the API models.")
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU is available here. Use one of the API models (GPT Image, GPT-5 or Stability AI).")
    try:
        import diffusers  # noqa: F401
    except ImportError:
        raise RuntimeError("The diffusers package is missing. Run %pip install diffusers accelerate in a notebook "
                           "cell, restart the kernel, and start the app again.")
    if GPU["name"] != key:
        free_gpu()                                   # only one model in memory at a time
        progress(0.1, desc="Loading the model (the first time downloads several GB)...")
        if key == "sd3_local":
            from diffusers import StableDiffusion3Pipeline
            token = os.getenv("HF_TOKEN")
            if not token:
                raise RuntimeError("SD3 Medium needs a Hugging Face token: add HF_TOKEN to the .env file in the parent "
                                   "folder and accept the model's license (see notebook 02).")
            pipe = StableDiffusion3Pipeline.from_pretrained(m["repo"], text_encoder_3=None, tokenizer_3=None,
                                                            torch_dtype=torch.float16, token=token)
        else:
            from diffusers import StableDiffusionXLPipeline
            pipe = StableDiffusionXLPipeline.from_pretrained(m["repo"], torch_dtype=torch.float16, variant="fp16",
                                                             use_safetensors=True)
        pipe.enable_model_cpu_offload()             # the GPU is shared: keep only the part in use on it
        GPU["name"], GPU["pipe"] = key, pipe
    progress(0.4, desc="Creating the image on the GPU...")
    w, h = SHAPES[shape]["wh"]
    gen = torch.Generator("cpu").manual_seed(int(seed)) if seed else None
    steps = 28 if key == "sd3_local" else 30
    try:
        if src:                               # change the current image: the same model in its image-to-image form
            if GPU["img"] is None:
                from diffusers import AutoPipelineForImage2Image
                GPU["img"] = AutoPipelineForImage2Image.from_pipe(GPU["pipe"])
            from PIL import Image
            init = Image.open(src).convert("RGB").resize((w, h))
            img = GPU["img"](prompt=prompt, negative_prompt=negative.strip() or None, image=init, strength=strength,
                             num_inference_steps=steps, generator=gen).images[0]
        else:
            img = GPU["pipe"](prompt=prompt, negative_prompt=negative.strip() or None, width=w, height=h,
                              num_inference_steps=steps, generator=gen).images[0]
    except torch.cuda.OutOfMemoryError:
        free_gpu()
        raise RuntimeError("The shared GPU is out of memory right now. Shut down your other notebooks (Running tab > "
                           "Shut Down), wait a little, or use one of the API models.")
    import io
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return buf.getvalue()


# ── screen handlers ──
def gallery():
    return [(h["file"], f"{h['n']}. {MODELS[h['model']]['label'].split(':')[0]}: {h['prompt'][:80]}") for h in HISTORY]


def reload_keys():
    """Read the .env file again, so a key added while the app runs works without restarting anything."""
    load_dotenv(dotenv_path=HERE.parent / ".env", override=True)


def needed_key(key):
    """The .env variable this model needs, or None."""
    m = MODELS[key]
    return {"openai": "OPENAI_API_KEY", "stability": "STABILITY_API_KEY",
            "stability_v1": "STABILITY_API_KEY"}.get(m["kind"]) or ("HF_TOKEN" if key == "sd3_local" else None)


def key_status(key):
    name = needed_key(key)
    if not name:
        return "No key needed."
    if os.getenv(name):
        return f"✅ {name} found."
    return (f"❌ **{name} is missing.** Add it to the .env file in the parent folder of this notebook, on its own line "
            f"({name}=\"your-key\"), save the file, and click Create image again; you do not need to restart the app.")


def friendly_error(e, key):
    """Turn the APIs' technical errors into what a student should do."""
    msg = str(e)
    name = needed_key(key) or "API key"
    if "401" in msg or "invalid_api_key" in msg or "Incorrect API key" in msg or "authorization" in msg.lower():
        return (f"❌ Your {name} was rejected: it may be mistyped, expired, or deleted. Check the line in your .env file "
                "(no spaces, the whole key inside the quotes), or create a new key, then click Create image again.")
    if "insufficient_quota" in msg or ("429" in msg and MODELS[key]["kind"] == "openai"):
        return ("❌ Your OpenAI account has no credit left, or billing is not set up. Add credit at "
                "platform.openai.com (Settings > Billing), or try a Stability AI or open-source model.")
    return f"⚠️ {msg}"


def on_model(key):
    reload_keys()
    m = MODELS[key]
    note = {"openai": "Runs through the OpenAI API.",
            "stability": "Runs through the Stability AI API (1 credit is about 1 cent).",
            "stability_v1": "Runs through Stability AI's older API, the one notebook 01 uses.",
            "local": "Runs on the GPU. The course server's GPU is shared: if it is busy, use an API model, and click "
                     "Free the GPU when you are done."}[m["kind"]]
    if not m["edit"]:
        note += " This model cannot change an existing image; it always starts over."
    return (gr.update(visible=m["neg"]), gr.update(visible=m["seed"]),
            gr.update(visible=m["edit"], value=False), gr.update(visible=False), f"*{note}* {key_status(key)}", "")


CHANGE_HINT = {
    "openai": "✏️ **OpenAI models (GPT Image and GPT-5):** describe **just the change**, for example *the white dog wears a red bandana*. It keeps the "
              "rest of the picture.",
    "other": "✏️ **This model:** describe **the whole picture you want, including the change**, for example *Two dogs "
             "sitting in front of a brick house on a snowy winter day*, and keep *How much the picture may change* "
             "at about 0.8. It redraws the picture using the current one as a starting point, so details may shift. "
             "For a small, exact change, GPT Image or GPT-5 works best."}


def on_change_toggle(change, key):
    """The slider is for the Stability and open-source models (GPT-5 decides by itself); the hint says how to write
    the prompt, which differs between the two."""
    other = MODELS[key]["kind"] != "openai"
    hint = CHANGE_HINT["other" if other else "openai"] if change else ""
    return gr.update(visible=bool(change) and other), hint


def on_generate(key, prompt, negative, shape, seed, change, strength, current, progress=gr.Progress()):
    """Create an image. With 'change' ticked, start from the current image instead of from scratch."""
    if not prompt.strip():
        return gr.update(), "✍️ Write a prompt first.", gallery(), gr.update()
    m = MODELS[key]
    reload_keys()
    name = needed_key(key)
    if name and not os.getenv(name):
        return gr.update(), key_status(key), gallery(), gr.update()
    src = None
    if change and m["edit"]:
        if not current or not Path(str(current)).exists():
            return gr.update(), ("✏️ There is no current image to change yet. Create one first, or click an image in "
                                 "*My images*."), gallery(), gr.update()
        src = str(current)
    if m["seed"] and not seed:                 # a random start, but remembered, so the next try can keep it
        seed = random.randint(1, 2_000_000_000)
    t = time.time()
    progress(0.05, desc="Changing your image..." if src else "Creating your image...")
    try:
        with LOCK:
            if m["kind"] == "openai":
                data = gen_openai(m, prompt.strip(), shape, src)
            elif m["kind"] == "stability":
                data = gen_stability(m, prompt.strip(), negative or "", shape, seed, src, strength)
            elif m["kind"] == "stability_v1":
                data = gen_stability_v1(m, prompt.strip(), negative or "", shape, seed, src, strength)
            else:
                data = gen_local(key, m, prompt.strip(), negative or "", shape, seed, progress, src, strength)
    except Exception as e:
        return gr.update(), friendly_error(e, key), gallery(), gr.update()
    f, n = save_image(data, key, prompt)
    secs = time.time() - t
    from_n = next((h["n"] for h in HISTORY if src and Path(h["file"]) == Path(src)), None)
    HISTORY.append(dict(n=n, model=key, prompt=prompt.strip(), negative=(negative or "").strip() if m["neg"] else "",
                        shape=shape, seed=int(seed) if m["seed"] else "", file=str(f), seconds=round(secs),
                        time=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                        changed_from=from_n if src else None, strength=strength if (src and m["kind"] != "openai") else None))
    how = (f"changed from image {from_n}" if from_n else "changed from the current image") if src else "created"
    tip = (f" Seed {seed}: keep it to get a similar picture when you change the prompt, or set it to 0 for a new start."
           if m["seed"] else "")
    return (str(f), f"✅ Image {n} {how} by **{m['label'].split(':')[0]}** in {secs:.0f} s. Saved as `{f.name}`.{tip}",
            gallery(), gr.update(value=seed) if m["seed"] else gr.update())


def on_pick(evt: gr.SelectData):
    """Clicking an image in My images makes it the current image and loads its model, prompt and seed."""
    h = HISTORY[evt.index]
    return (h["model"], h["prompt"], h["negative"], h["shape"], h["seed"] or 0, h["file"],
            f"Image {h['n']} is now the current image. Change the prompt and click **Create image**, or tick "
            "**Change the current image** to edit this picture.")


def on_download_all():
    if not HISTORY:
        return None, "Create an image first."
    rows = "".join(
        f"<tr><td>{h['n']}</td><td><img src='{Path(h['file']).name}' width='220'></td><td>{html.escape(MODELS[h['model']]['label'].split(':')[0])}"
        f"</td><td>{html.escape(h['prompt'])}" + (f"<br><i>Negative:</i> {html.escape(h['negative'])}" if h['negative'] else "")
        + (f"<br><i>(changed image {h['changed_from']}" + (f", how much to change {h['strength']}" if h.get('strength') else "")
           + ")</i>" if h.get('changed_from') else "")
        + f"</td><td>{h['shape']}{', seed ' + str(h['seed']) if h['seed'] != '' else ''}</td><td>{h['seconds']} s</td>"
          f"<td>{h['time']}</td></tr>" for h in HISTORY)
    log = (f"<!doctype html><html><head><meta charset='utf-8'><title>My image prompts</title><style>body{{font-family:"
           f"Segoe UI,Arial;max-width:1100px;margin:20px auto}}td,th{{border:1px solid #ccc;padding:6px;vertical-align:"
           f"top}}table{{border-collapse:collapse}}</style></head><body><h1>My image prompts</h1><p>{len(HISTORY)} images,"
           f" created with Image Studio. Keep the images in the same folder as this file.</p><table><tr><th>#</th>"
           f"<th>Image</th><th>Model</th><th>Prompt</th><th>Settings</th><th>Time to create</th><th>When</th></tr>"
           f"{rows}</table></body></html>")
    z = Path(tempfile.gettempdir()) / f"gradio_{getpass.getuser()}" / f"my_images_{datetime.datetime.now():%Y%m%d_%H%M}.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for h in HISTORY:
            zf.write(h["file"], Path(h["file"]).name)
        zf.writestr("my_prompts.html", log)
    return str(z), f"✅ {len(HISTORY)} images and my_prompts.html (every prompt and setting) in one zip file."


def on_free_gpu():
    had = GPU["name"]
    free_gpu()
    return "✅ The GPU memory is free." if had else "No open-source model was loaded."


# My images: Gradio stretches the gallery to as many columns as there are images (two images = two half-screen
# tiles, cut off by the box). Fixed-size thumbnails show each whole picture, several per row, and the section grows.
CSS = """
#mypics .grid-container { grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)) !important;
                          grid-auto-rows: auto !important; }
#mypics, #mypics .gallery-container, #mypics .grid-wrap { height: auto !important; min-height: 0 !important;
                                                          max-height: none !important; }
#mypics .thumbnail-item { aspect-ratio: 3 / 2 !important; height: auto !important; width: 100% !important; }
#mypics .thumbnail-item img { object-fit: contain !important; }
"""


def build():
    with gr.Blocks(title="Image Studio") as demo:
        gr.Markdown("# 🎨 Image Studio\nPick a model, write a prompt, and create an image. Refine the prompt and try "
                    "again; every image is saved with its prompt for your report.")
        with gr.Row():
            with gr.Column(scale=2):
                model = gr.Dropdown(CHOICES, value="gpt5", label="Model")
                model_note = gr.Markdown(on_model("gpt5")[4])
                prompt = gr.Textbox(lines=4, label="Prompt: describe the image you want",
                                    placeholder="A red fox curled up asleep in a snowy pine forest at dawn, soft golden "
                                                "light, watercolor style")
                negative = gr.Textbox(lines=2, label="Negative prompt (optional): what to leave out",
                                      placeholder="blurry, text, extra fingers", visible=False)
                with gr.Row():
                    shape = gr.Radio(list(SHAPES), value="Square", label="Shape")
                    seed = gr.Number(0, precision=0, visible=False,
                                     label="Seed: the random start of the picture (filled in for you; keep it to get a "
                                           "similar picture, 0 = a new start)")
                change_last = gr.Checkbox(False, label="✏️ Change the current image instead of starting over (tick it "
                                                       "to see how to write the prompt for this model)")
                strength = gr.Slider(0.3, 0.95, value=0.8, step=0.05, visible=False,
                                     label="How much the picture may change: about 0.8 to apply your change and keep the "
                                           "layout; lower keeps the picture almost the same")
                change_hint = gr.Markdown()
                go = gr.Button("🎨 Create image", variant="primary")
                gr.Markdown(REFINE_NOTE)
                status = gr.Markdown()
            with gr.Column(scale=3):
                image = gr.Image(type="filepath", label="Your image (use the download button at the top right)",
                                 height=560, interactive=False)
        with gr.Accordion("💡 Tips for better image prompts", open=False):
            gr.Markdown(TIPS)
        gr.Markdown("### My images\nClick an image to make it the current image again (with its model, prompt and "
                    "seed), then refine it.")
        pics = gr.Gallery(gallery(), columns=6, height="auto", object_fit="contain", label="My images",
                          allow_preview=False, elem_id="mypics")
        with gr.Row():
            dl = gr.Button("⬇️ Download all images and prompts (.zip)")
            free = gr.Button("🧹 Free the GPU (open-source models)")
            quit_btn = gr.Button("⏹ Quit the app", variant="stop")
        dl_note = gr.Markdown()
        dl_file = gr.File(label="Your images and prompt log")

        model.change(on_model, model, [negative, seed, change_last, strength, model_note, change_hint])
        demo.load(on_model, model, [negative, seed, change_last, strength, model_note, change_hint])   # key status is current on every visit
        change_last.change(on_change_toggle, [change_last, model], [strength, change_hint])
        go.click(on_generate, [model, prompt, negative, shape, seed, change_last, strength, image],
                 [image, status, pics, seed])
        pics.select(on_pick, None, [model, prompt, negative, shape, seed, image, status])
        dl.click(on_download_all, None, [dl_file, dl_note])
        free.click(on_free_gpu, None, dl_note)
        quit_btn.click(lambda: (free_gpu(), threading.Timer(1, demo.close).start(),
                                "The app has stopped (and freed the GPU). You can close this tab.")[2], None, dl_note)
    return demo


def hub_link_options():
    """Launch options that open the app through the course server (JupyterHub's proxy) instead of gradio.live.
    Use it when the gradio.live link does not work. Only you, logged in to the server, can open this link."""
    import socket
    prefix = os.environ.get("JUPYTERHUB_SERVICE_PREFIX")          # e.g. /user/<your name>/
    if not prefix:
        raise RuntimeError("hub=True works only on the course's JupyterHub server. Use launch() instead.")
    public = os.environ.get("JUPYTERHUB_PUBLIC_URL", "")           # https://<server>/user/<your name>/ if the hub sets it
    base = public if public.startswith("http") else "https://hpc.bryant.edu" + prefix
    with socket.socket() as s:                                     # a free port for the app
        s.bind(("", 0))
        port = s.getsockname()[1]
    url = f"{base.rstrip('/')}/proxy/{port}"                       # the full https address, so the browser's calls work
    return url, dict(share=False, server_port=port, root_path=url, inline=False, quiet=True)


def hub_link_message(url):
    print(f"Open the app here: {url}/\n(This link uses the course server instead of gradio.live, so it opens only for "
          "you while you are logged in to the server.)")


def launch(share=True, hub=False):
    """Start the app. On the HPC server, open the https://....gradio.live link it prints.
    If that link does not work, use launch(hub=True) to open the app through the course server instead."""
    demo = build()
    if hub:
        url, options = hub_link_options()
        demo.launch(show_error=True, css=CSS, **options)
        hub_link_message(url)
    else:
        demo.launch(share=share, show_error=True, css=CSS)
    return demo
