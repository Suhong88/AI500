"""Campaign Studio: a guided app for the "AI marketing content generator" group project (Module 8 ideas).

Used by "Campaign Studio App.ipynb" in this folder:   from campaign_studio import launch; launch()

Five steps, one tab each:
1. Message: the team describes the campaign's purpose (and may upload a document with the facts). A language model
   drafts the message for the chosen channel, using only those facts; the team edits it or asks for changes.
2. Images: the model writes image prompts that fit the message, and GPT Image 2.6 draws them (an uploaded product
   photo keeps the product real). The team changes, redraws and picks the images.
3. Audio ad: the model writes a 15- or 30-second audio ad script (streaming, podcast, radio or in-store); the team edits
   it, picks a voice and describes the delivery, and text-to-speech records it.
4. Video (optional): the model writes a prompt and a narration the team can edit; Gemini Omni Flash makes a short clip,
   with the narrator speaking those words (or the team uploads a clip from another web tool).
5. Evaluate: the team scores each campaign (at least two) on the same criteria, with comments, and compares them.
Everything is saved in my_campaign.json and the my_campaign_files folder.
"""
import base64
import getpass
import html
import io
import json
import os
import re
import shutil
import tempfile
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

# Gradio keeps files it serves in /tmp/gradio, which belongs to whoever used Gradio first on a shared server.
_user_tmp = Path(tempfile.gettempdir()) / f"gradio_{getpass.getuser()}"
_user_tmp.mkdir(parents=True, exist_ok=True)
os.environ["GRADIO_TEMP_DIR"] = str(_user_tmp)

import gradio as gr
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

HERE = Path.cwd()
PROJECT_FILE = HERE / "my_campaign.json"
MEDIA = HERE / "my_campaign_files"
REPORT_FILE = HERE / "my_campaign_results.html"
WRITER_MODEL = "gpt-5.4"              # the default writer: message, image prompts, audio ad script, video prompt, narration
# Each tab lets the team choose the writing model, so they can compare models (the model used is saved with each part).
WRITER_CHOICES = [("gpt-5.4-mini: fast, lowest cost", "gpt-5.4-mini"),
                  ("gpt-5.4: balanced (default)", "gpt-5.4"),
                  ("gpt-5.5: most capable, highest cost", "gpt-5.5")]
TTS_MODEL = "gpt-4o-mini-tts"         # records the audio ad (as in Module 8, notebook 04)
IMAGE_MODEL = "gpt-image-2.6-sunburst"
STABILITY = "https://api.stability.ai"
# The image models a team can choose in tab 2 (the Stability models are the ones from Module 8, notebook 01).
# photo: how the model uses the team's product photo; edit: whether it can change an existing image.
IMAGE_MODELS = {
    "gpt_image": dict(name="GPT Image 2.6", kind="openai", cost="about 4 cents", photo="reference", edit=True,
                      label="GPT Image 2.6 (OpenAI, default): keeps your product photo's product; about 4 cents an image"),
    "ultra": dict(name="Stable Image Ultra", kind="stability", path="generate/ultra", cost="8 credits", photo="start",
                  edit=True, label="Stable Image Ultra (Stability AI): highest quality; 8 credits (about 8 cents)"),
}
IMAGE_CHOICES = [(m["label"], k) for k, m in IMAGE_MODELS.items()]
NO_TEXT = "text, words, letters, logo, watermark, signature"      # the negative prompt for the Stability models
GEMINI_VIDEO_MODEL = "gemini-omni-1.2-flash"   # tab 4: an AI video model (needs a Gemini API key with billing)
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
CHANNELS = {"Instagram post": "an Instagram post: a short caption (40-120 words) that ends with a call to action, and "
                              "3-8 relevant hashtags",
            "LinkedIn post": "a LinkedIn post: professional, 60-150 words, a business angle, 1-3 hashtags",
            "Email": "a marketing email: a subject line, then 80-150 words, then a clear call to action",
            "Flyer or poster": "a flyer: a headline, three short lines, and a call to action; no hashtags"}
TONES = ["Friendly", "Professional", "Playful", "Inspiring", "Urgent"]
VOICES = ["coral", "alloy", "ash", "ballad", "echo", "fable", "nova", "onyx", "sage", "shimmer", "verse"]
AD_PLACEMENTS = {"Streaming music or podcast ad": "an ad between songs or in a podcast; listeners may be busy, so be "
                                                  "short and vivid",
                 "Radio ad": "a local radio spot; say the name and the offer twice",
                 "In-store announcement": "an announcement customers hear inside the store; friendly, about what is "
                                          "on offer right now"}
VIDEO_SHAPES = {"Vertical (Reels, TikTok, Shorts)": (720, 1280), "Landscape (YouTube, website)": (1280, 720)}
REQUIRED_PARTS = ["Message", "Images", "Audio ad"]   # the video is optional
MIN_CAMPAIGNS = 2                     # the project asks each team to make and evaluate at least two campaigns
CRITERIA = [  # (part, criterion, what a 5 looks like)
    ("Message", "On target", "fits the purpose, the audience and the channel"),
    ("Message", "Accurate", "uses only true facts from the purpose and the document; nothing made up"),
    ("Message", "Clear call to action", "the reader knows exactly what to do next"),
    ("Message", "Tone", "the right tone for the audience"),
    ("Images", "Appeal", "attractive and professional"),
    ("Images", "Fit", "match the message and show the product well"),
    ("Images", "No flaws", "no strange details, distorted products or garbled text"),
    ("Audio ad", "Clear and easy to follow", "every word is clear; one idea at a time; no reading aloud of symbols"),
    ("Audio ad", "Fits the brand", "the voice and delivery suit the brand and the audience"),
    ("Audio ad", "Memorable call to action", "listeners remember the name, the offer and what to do"),
    ("Video", "Realism", "the motion looks natural; people and the product look right"),
    ("Video", "Fits the message", "shows the product and the offer the campaign is about"),
    ("Video", "Narration", "every word is clear and correct, in a voice that fits"),
    ("Video", "No flaws", "no warped hands, faces or products, no garbled text"),
]
AI_VIDEO_TOOLS = ["Gemini Omni Flash (in this app)", "Google Gemini or Flow (Veo)", "Kling AI", "Runway", "Luma Dream Machine", "Pika",
                  "Hailuo (MiniMax)", "Dreamina (CapCut)", "Other"]

load_dotenv(dotenv_path=HERE.parent / ".env", override=True)
_client = None
LOCK = threading.Lock()


def client():
    global _client
    _client = _client or OpenAI()
    return _client


# ════════════════════════════════════════════════════════════════════════════
# The saved project: a list of campaigns
# ════════════════════════════════════════════════════════════════════════════
DATA = {"campaigns": [], "current": None, "comparison": ""}


def save():
    with LOCK:
        PROJECT_FILE.write_text(json.dumps(DATA, indent=1, ensure_ascii=False), encoding="utf-8")


def load():
    if PROJECT_FILE.exists():
        try:
            d = json.loads(PROJECT_FILE.read_text(encoding="utf-8"))
            camps = [c for c in d.get("campaigns", []) if isinstance(c, dict) and "purpose" in c]
            DATA["campaigns"] = camps
            cur = d.get("current")
            DATA["current"] = cur if isinstance(cur, int) and 0 <= cur < len(camps) else (len(camps) - 1 if camps else None)
            DATA["comparison"] = str(d.get("comparison", ""))
        except Exception as e:
            print("Could not read my_campaign.json:", e)


def campaign():
    i = DATA["current"]
    return DATA["campaigns"][i] if i is not None and 0 <= i < len(DATA["campaigns"]) else None


def new_campaign():
    c = {"id": datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3], "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
         "title": "New campaign", "purpose": "", "audience": "", "channel": "Instagram post", "tone": "Friendly",
         "doc_name": "", "doc_text": "", "message": "", "images": [], "photo": "",
         "ai_video": dict(AIV_DEFAULT),
         "eval": {"rows": []}}
    DATA["campaigns"].append(c)
    DATA["current"] = len(DATA["campaigns"]) - 1
    return c


def camp_dir(c):
    d = MEDIA / c["id"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def no_key():
    load_dotenv(dotenv_path=HERE.parent / ".env", override=True)
    if not os.getenv("OPENAI_API_KEY"):
        return ("❌ **OPENAI_API_KEY is missing.** Add it to the .env file in the parent folder of this notebook "
                "(OPENAI_API_KEY=\"your-key\"), save the file, and click again; you do not need to restart the app.")
    return None


class StabilityError(RuntimeError):
    """A Stability AI problem, already worded for the team."""


def friendly(e):
    msg = str(e)
    if isinstance(e, StabilityError):
        return f"⚠️ {msg}"
    if "401" in msg or "invalid_api_key" in msg or "Incorrect API key" in msg:
        return "❌ Your API key was rejected. Check the line in your .env file, or create a new key."
    if "insufficient_quota" in msg:
        return "❌ Your OpenAI account has no credit left. Add credit at platform.openai.com (Settings > Billing)."
    if "moderation" in msg.lower() or "safety" in msg.lower():
        return "⚠️ The image service declined this request (content moderation). Change the description and try again."
    return f"⚠️ {type(e).__name__}: {msg[:400]}"


def ask_json(model, system, user, images=()):
    """One call to a language model that returns JSON; images (optional) are file paths it should look at."""
    content = user if not images else [{"type": "text", "text": user}] + [
        {"type": "image_url", "image_url": {"url": data_url(p, 640)}} for p in images]
    r = client().chat.completions.create(model=model, response_format={"type": "json_object"},
                                         messages=[{"role": "system", "content": system},
                                                   {"role": "user", "content": content}])
    return json.loads(r.choices[0].message.content)


# ── which model made what (saved with each part, so teams can compare models) ──
STEPS = ["message", "planner", "image", "audio", "video"]   # the model dropdowns: tabs 1, 2 (two), 3 and 4


def chosen(c, step):
    """The model the team last chose for a step in this campaign (kept when the screen refreshes)."""
    default = "gpt_image" if step == "image" else WRITER_MODEL
    model = ((c or {}).get("choices") or {}).get(step) or default
    return default if step == "image" and model not in IMAGE_MODELS else model


def remember_choice(c, step, model):
    if c and model:
        c.setdefault("choices", {})[step] = model


def note_model(holder, key, model, fresh=False):
    """Record the model that wrote or changed a part: a new draft starts the list, a revision adds to it."""
    models = [] if fresh else list(holder.get(key) or [])
    if not models or models[-1] != model:
        models.append(model)
    holder[key] = models


def chain(models, default):
    """'gpt-5.4' or 'gpt-5.4, then gpt-5.5' (parts made before the app saved models used the default)."""
    return ", then ".join(models or [default])


def image_model_names(im):
    return chain([IMAGE_MODELS.get(k, {}).get("name", k) for k in im.get("models") or []], "GPT Image 2.6")


def unique(items):
    return list(dict.fromkeys(items))


def models_used(c):
    """(part, models) for each part this campaign has: for the Evaluate tab and the results file."""
    rows = []
    if not c:
        return rows
    if c["message"].strip():
        rows.append(("Message", chain(c.get("message_models"), WRITER_MODEL)))
    ims = picked(c) or (c or {}).get("images", [])
    if ims:
        rows.append(("Image prompts", ", ".join(unique(im.get("planner") or WRITER_MODEL for im in ims))))
        rows.append(("Images", "; ".join(unique(image_model_names(im) for im in ims))))
    if c and audio_ad(c)["script"].strip():
        rows.append(("Audio ad", f"script by {chain(audio_ad(c).get('writers'), WRITER_MODEL)}; voice by {TTS_MODEL}"))
    if c and (ai_video(c)["prompt"].strip() or ai_video_file(c)):
        a = ai_video(c)
        rows.append(("Video", f"prompt and narration by {chain(a.get('writers'), WRITER_MODEL)}" +
                     (f"; clip by {a['tool']}" if a["tool"] and ai_video_file(c) else "")))
    return rows


def models_md(c):
    rows = models_used(c)
    if not rows:
        return ""
    return ("**Models used in this campaign:** " + " · ".join(f"{p}: {m}" for p, m in rows) +
            ". *If you tried different models, say in your comments what the difference was.*")


# ════════════════════════════════════════════════════════════════════════════
# 1. Message
# ════════════════════════════════════════════════════════════════════════════
def read_document(path):
    """The text of an uploaded PDF, Word or text file (the first 15,000 characters)."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        text = "\n".join(page.extract_text() or "" for page in PdfReader(str(p)).pages)
    elif ext == ".docx":
        import docx
        d = docx.Document(str(p))
        text = "\n".join(x.text for x in d.paragraphs) + "\n" + "\n".join(
            " | ".join(cell.text for cell in row.cells) for t in d.tables for row in t.rows)
    else:
        text = p.read_text(encoding="utf-8", errors="ignore")
    return re.sub(r"\n{3,}", "\n\n", text).strip()[:15000]


def facts(c):
    return (f"Purpose of the campaign: {c['purpose']}\nAudience: {c['audience'] or '(not given)'}\n" +
            (f"\nDocument with the facts ({c['doc_name']}):\n{c['doc_text']}\n" if c["doc_text"] else ""))


WRITER_RULES = ("You are an experienced marketing copywriter. Use ONLY facts stated in the purpose and the document. "
                "If a fact the message needs is missing (a price, a date, an address, a website), write a placeholder "
                "in square brackets, such as [ADD: price], instead of inventing it. Never make health, safety or "
                "performance claims the facts do not support, and do not mention real people or other brands.")


def message_text(out):
    """The model's JSON message as one editable text."""
    parts = [str(out.get("headline", "")).strip(), str(out.get("body", "")).strip(),
             str(out.get("call_to_action", "")).strip()]
    tags = out.get("hashtags") or []
    tags = " ".join("#" + str(t).lstrip("#") for t in (tags if isinstance(tags, list) else str(tags).split()) if str(t).strip())
    return "\n\n".join(x for x in parts + [tags] if x)


def draft_message(c, request="", model=WRITER_MODEL):
    system = (WRITER_RULES + f"\n\nWrite {CHANNELS[c['channel']]}. Tone: {c['tone']}. Reply with JSON "
              "{\"title\": a short name for this campaign (3-6 words), \"headline\": ..., \"body\": ..., "
              "\"call_to_action\": ..., \"hashtags\": [...] (empty list if the channel has none), \"missing\": [facts "
              "you marked with ADD]}. For an email, the headline is the subject line.")
    user = facts(c)
    if request:
        user += (f"\nThe current message (the team may have edited it by hand):\n{c['message']}\n\nRevise it as asked: "
                 f"{request}\nKeep every other sentence word for word, including any the team added; the team's edits "
                 "come before the writing rules above.")
    out = ask_json(model, system, user)
    return message_text(out), str(out.get("title") or "").strip(), [str(x) for x in out.get("missing", [])]


# ════════════════════════════════════════════════════════════════════════════
# 2. Images
# ════════════════════════════════════════════════════════════════════════════
def png_bytes(path, size=None):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if size:
        im.thumbnail(size)
    buf = io.BytesIO(); im.save(buf, format="PNG")
    return buf.getvalue()


def data_url(path, max_w=768):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)))
    buf = io.BytesIO(); im.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def image_ideas(c, n, style, model=WRITER_MODEL):
    system = ("You are an art director. Plan images for a marketing campaign. Each image shows a different idea (the "
              "product, people enjoying it, the place, a mood), all in the same visual style. No words, letters or logos "
              "in the images: the message carries the words. Do not show real people or other brands. Reply with JSON "
              "{\"images\": [{\"idea\": 2-5 words, \"prompt\": a detailed image prompt: subject, setting, light, framing, "
              "style}]}.")
    user = (facts(c) + f"\nThe message:\n{c['message']}\n\nVisual style: {style or 'natural, high-quality photography'}. "
            f"Plan {n} images." + (" A photo of the product is provided: feature this exact product." if c["photo"] else ""))
    out = ask_json(model, system, user)
    return [{"idea": str(x.get("idea", "")), "prompt": str(x.get("prompt", ""))} for x in out.get("images", [])][:n]


def stability_key():
    load_dotenv(dotenv_path=HERE.parent / ".env", override=True)
    return os.getenv("STABILITY_API_KEY")


def draw_stability(c, m, prompt, src=None, base_prompt=""):
    """Stable Image Ultra (Stability AI, as in Module 8, notebook 01): a new picture, or a change to `src` (image-to-image).
    Stability has no reference pictures: a product photo can only be the starting image, so the product may change."""
    import requests
    data = {"prompt": prompt, "output_format": "png", "negative_prompt": NO_TEXT}
    start, strength = None, None
    if src:                                            # change: redraw the current picture with the change added
        start, strength = src, 0.5
        data["prompt"] = f"{base_prompt} {prompt}".strip()
    elif m["photo"] == "start" and c["photo"] and Path(c["photo"]).exists():
        start, strength = c["photo"], 0.65             # start from the product photo; the scene comes from the prompt
    if start and m["edit"]:
        files = {"image": ("start.png", png_bytes(start, (1536, 1536)), "image/png")}
        data["strength"] = strength
    else:
        files = {"none": ""}
        data["aspect_ratio"] = "1:1"
    if m.get("model"):
        data["model"] = m["model"]
    r = requests.post(f"{STABILITY}/v2beta/stable-image/{m['path']}", files=files, data=data, timeout=180,
                      headers={"Authorization": f"Bearer {stability_key()}", "Accept": "image/*"})
    if not r.ok:
        try:
            msg = r.json()
            msg = msg.get("errors") or msg.get("message") or msg.get("name") or msg
        except ValueError:
            msg = r.text[:300]
        if r.status_code == 401:
            raise StabilityError("Your Stability AI key was rejected. Check the STABILITY_API_KEY line in your .env file.")
        if r.status_code == 402:
            raise StabilityError("Your Stability AI account is out of credits. Add credits at platform.stability.ai, "
                                 "or choose GPT Image 2.6.")
        if r.status_code == 403:
            raise StabilityError(f"Stability AI declined this prompt (content moderation). Change it and try again. ({msg})")
        raise StabilityError(f"Stability AI error {r.status_code}: {msg}")
    f = camp_dir(c) / f"image_{datetime.now():%H%M%S%f}.png"
    f.write_bytes(r.content)
    return str(f)


def draw(c, prompt, src=None, model="gpt_image", base_prompt=""):
    """Draw with the chosen image model: a new picture, or a change to `src` (base_prompt is the picture's own prompt,
    which the Stability models need to redraw it). For GPT Image 2.6, the team's product photo is a reference picture."""
    m = IMAGE_MODELS[model]
    if m["kind"] == "stability":
        return draw_stability(c, m, prompt, src, base_prompt)
    refs =[("product.png", png_bytes(c["photo"], (1536, 1536)), "image/png")] if c["photo"] and Path(c["photo"]).exists() else []
    if src:
        inputs = [("current.png", png_bytes(src), "image/png")] + refs
        r = client().images.edit(model=IMAGE_MODEL, image=inputs, size="1024x1024", quality="medium",
                                 prompt=f"Change this picture: {prompt}. Keep everything else the same. No words, "
                                        "letters or logos.")
    elif refs:
        r = client().images.edit(model=IMAGE_MODEL, image=refs, size="1024x1024", quality="medium",
                                 prompt=prompt + " Show the product exactly as in the reference photo. No words, letters "
                                                 "or logos.")
    else:
        r = client().images.generate(model=IMAGE_MODEL, size="1024x1024", quality="medium",
                                     prompt=prompt + " No words, letters or logos.")
    f = camp_dir(c) / f"image_{datetime.now():%H%M%S%f}.png"
    f.write_bytes(base64.b64decode(r.data[0].b64_json))
    return str(f)


def picked(c):
    return [im for im in c["images"] if im.get("picked") and Path(im["file"]).exists()]


# ════════════════════════════════════════════════════════════════════════════
# 3. Audio ad: a script written for the ear, recorded with text-to-speech
# ════════════════════════════════════════════════════════════════════════════
AD_DEFAULT = {"placement": list(AD_PLACEMENTS)[0], "length": 30, "script": "", "voice": "coral",
              "style": "Warm, friendly and upbeat, like a local radio host; smile while speaking; natural pace.",
              "file": "", "seconds": 0.0}


def audio_ad(c):
    """The campaign's audio ad (campaigns saved by an older version get the missing fields)."""
    a = c.setdefault("audio", {})
    for k, v in AD_DEFAULT.items():
        a.setdefault(k, v)
    return a


def audio_ad_file(c):
    f = audio_ad(c)["file"] if c else ""
    return f if f and Path(f).exists() else None


def write_ad_script(c, current="", request="", model=WRITER_MODEL):
    """An audio ad script for the ear (or a revision of the team's current script), and how it should be spoken."""
    a = audio_ad(c)
    words = int(a["length"] * 2.4)
    system = (WRITER_RULES + f"\n\nWrite an audio ad of about {a['length']} seconds (at most {words} words) for "
              f"{AD_PLACEMENTS[a['placement']]}. Write for the EAR: short sentences, one idea at a time, say the brand "
              "name early and again at the end, finish with one clear call to action. Write numbers, dates and "
              "prices the way they are spoken (\"twenty percent off\", \"October first\"). No hashtags, emojis, "
              "web symbols or stage directions: every word you write will be read aloud. Reply with JSON "
              "{\"script\": the words to speak, \"delivery\": 1-2 sentences on how the voice should sound, for a "
              "text-to-speech model}.")
    user = f"{facts(c)}\nThe campaign message (for the facts and the tone):\n{c['message']}"
    if current.strip() and request:
        user += (f"\n\nThe current script (the team may have edited it by hand):\n{current.strip()}\n\nChange it as "
                 f"asked: {request}\nKeep every other sentence of the current script word for word, including any the "
                 "team added; the team's edits come before the writing rules above. If the script gets too long, "
                 "shorten your own sentences, never the team's.")
    elif request:
        user += f"\n\nWhat the team wants in the ad: {request}"
    out = ask_json(model, system, user)
    return str(out.get("script", "")).strip(), str(out.get("delivery", "")).strip()


def record_ad(c):
    """Record the script with text-to-speech; returns the file and its length in seconds."""
    import wave
    a = audio_ad(c)
    r = client().audio.speech.create(model=TTS_MODEL, voice=a["voice"], input=a["script"], instructions=a["style"],
                                     response_format="wav")
    out = camp_dir(c) / f"audio_ad_{datetime.now():%H%M%S}.wav"
    out.write_bytes(r.content)
    try:   # a streamed WAV has a placeholder length in its header, so measure the audio data instead
        with wave.open(str(out)) as w:
            bytes_per_second = w.getframerate() * w.getnchannels() * w.getsampwidth()
        data = r.content
        start = data.find(b"data") + 8 if b"data" in data[:200] else 44
        secs = (len(data) - start) / float(bytes_per_second)
    except Exception:
        secs = 0.0
    if a["file"] and a["file"] != str(out):
        remove(a["file"])
    a.update(file=str(out), seconds=round(secs, 1))
    return str(out), secs


# ════════════════════════════════════════════════════════════════════════════
# 4. Video (optional): Gemini makes a clip with the team's narration, or the team uploads one
# ════════════════════════════════════════════════════════════════════════════
AIV_DEFAULT = {"tool": "", "prompt": "", "tip": "", "seconds": 8, "shape": list(VIDEO_SHAPES)[0], "clip": "",
               "interaction_id": "",
               "narration": "", "style": "a warm, friendly, upbeat narrator", "file": "", "notes": ""}


def ai_video(c):
    """The campaign's AI-video record (campaigns saved by an older version get the missing fields)."""
    a = c.setdefault("ai_video", {})
    a.setdefault("shape", c.get("video", {}).get("shape", list(VIDEO_SHAPES)[0]))   # older campaigns kept it there
    for k, v in AIV_DEFAULT.items():
        a.setdefault(k, v)
    return a


def ai_video_file(c):
    f = ai_video(c)["file"] if c else ""
    return f if f and Path(f).exists() else None


def write_video_prompt(c, current="", request="", seconds=8, model=WRITER_MODEL):
    """A prompt for a video model, or a revision of the team's current prompt."""
    w, h = VIDEO_SHAPES.get(ai_video(c)["shape"], (720, 1280))
    system = (f"You write prompts for AI video generators (such as Gemini Omni, Veo, Kling or Runway). Write ONE prompt "
              f"for a {int(seconds)}-second marketing clip: a single continuous shot. Describe, in plain sentences, the "
              "subject, what moves or happens, the setting, the lighting, the camera movement and the mood, and the "
              "background sound and music. Do not write any spoken words: the team's narration is added to the prompt "
              "separately. "
              "Show the product the way the message and the images describe it. No on-screen text, logos or captions "
              "(video models garble text), no real people or brands. Use only facts from the message. Reply with JSON "
              "{\"prompt\": the prompt, 60-120 words, \"first_frame_tip\": one sentence on which of the chosen images "
              "to use as the starting frame, and why}.")
    pics = picked(c)
    user = (f"The message:\n{c['message']}\n\nShape: {'vertical 9:16' if h > w else 'landscape 16:9'}.\n\n"
            "The chosen images:\n" + ("\n".join(f"{k + 1}. {im['idea']}" for k, im in enumerate(pics)) or "(none)"))
    if current.strip() and request:
        user += (f"\n\nThe current prompt (the team may have edited it by hand):\n{current.strip()}\n\nChange it as "
                 f"asked. Keep every other detail and every sentence the team wrote, word for word: {request}")
    elif request:
        user += f"\n\nWhat the team wants the clip to show: {request}"
    out = ask_json(model, system, user, images=[im["file"] for im in pics[:4]])
    return str(out.get("prompt", "")).strip(), str(out.get("first_frame_tip", "")).strip()


def gemini_key():
    load_dotenv(dotenv_path=HERE.parent / ".env", override=True)
    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")


def gemini_error(e):
    """A short, useful message for a failed Gemini call."""
    import urllib.error
    if isinstance(e, urllib.error.HTTPError):
        try:
            msg = json.loads(e.read().decode()).get("error", {}).get("message", "")
        except Exception:
            msg = ""
        if e.code in (401, 403) or "API key not valid" in msg:
            return "❌ Your Gemini API key was rejected. Check the GEMINI_API_KEY line in your .env file."
        if e.code == 429 or "quota" in msg.lower() or "billing" in msg.lower():
            return ("❌ Gemini refused for quota or billing reasons. Making video needs a Gemini API key with billing "
                    f"turned on (aistudio.google.com > Billing). Details: {msg[:200]}")
        if "previous" in msg.lower() and "interaction" in msg.lower():
            return "⚠️ Gemini no longer has this clip (it keeps clips for 14 days). Make a new clip instead."
        return f"⚠️ Gemini error {e.code}: {msg[:300]}"
    if "timed out" in str(e).lower():
        return "⚠️ Gemini took too long to answer. Try again in a minute."
    return friendly(e)


def gemini_clip(c, prompt, frame=None, seconds=8, change=""):
    """Make a clip with Gemini Omni Flash (or change the last one), save it, and return its path."""
    import urllib.request
    a = ai_video(c)
    w, h = VIDEO_SHAPES.get(ai_video(c)["shape"], (720, 1280))
    if change:      # conversational editing: Gemini remembers the clip it made, so we only send the change
        body = {"model": GEMINI_VIDEO_MODEL, "previous_interaction_id": a["interaction_id"], "input": change}
    else:
        parts = prompt
        if frame:   # image-to-video: the clip starts from one of the team's chosen images
            parts = [{"type": "image", "mime_type": "image/png" if str(frame).lower().endswith(".png") else "image/jpeg",
                      "data": base64.b64encode(Path(frame).read_bytes()).decode()},
                     {"type": "text", "text": "Start the video from this image. " + prompt}]
        body = {"model": GEMINI_VIDEO_MODEL, "input": parts,
                "response_format": {"type": "video", "aspect_ratio": "9:16" if h > w else "16:9",
                                    "duration": f"{int(seconds)}s"}}
    key = gemini_key()
    req = urllib.request.Request(GEMINI_URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key})
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.load(r)
    video = next((x for st in out.get("steps", []) for x in (st.get("content") or []) if x.get("type") == "video"), None)
    if not video:
        text = " ".join(x.get("text", "") for st in out.get("steps", []) for x in (st.get("content") or [])
                        if x.get("type") == "text")
        raise RuntimeError("Gemini did not return a video. " + (text[:300] or "Try changing the prompt."))
    if video.get("data"):
        data = base64.b64decode(video["data"])
    else:
        with urllib.request.urlopen(urllib.request.Request(video["uri"], headers={"x-goog-api-key": key}), timeout=300) as r:
            data = r.read()
    f = camp_dir(c) / f"clip_{datetime.now():%H%M%S}.mp4"
    f.write_bytes(data)
    return str(f), out.get("id", "")


def remove(path):
    """Delete an old media file; a file still open elsewhere (Windows) is simply left behind."""
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        pass


def set_clip(c, path, interaction_id=""):
    """Use a new clip (from Gemini or uploaded); the narration has to be added again."""
    a = ai_video(c)
    for old in (a["clip"], a["file"]):
        if old and Path(old).parent == camp_dir(c) and old != path:
            remove(old)
    a.update(clip=path, file=path, interaction_id=interaction_id)


def write_narration(c, seconds, model=WRITER_MODEL):
    """Words for the narrator, short enough to be spoken within the clip."""
    a = ai_video(c)
    words = max(6, int(seconds * 2.0) - 2)
    system = (f"You write the narration for a {int(seconds)}-second marketing video clip. At most {words} words, so it "
              "fits the clip when spoken at a natural pace. Name the product and the offer, use only facts from the "
              "message, and end with the call to action. Reply with JSON {\"narration\": the words to speak, "
              "\"narrator\": a few words on who speaks and how, for example: a warm, friendly young female narrator}.")
    out = ask_json(model, system, f"The message:\n{c['message']}\n\nWhat the clip shows:\n{a['prompt']}")
    return str(out.get("narration", "")).strip(), str(out.get("narrator", "")).strip()


def full_prompt(c):
    """What is sent to the video model: the visual prompt plus the narration, spoken by the model in the clip."""
    a = ai_video(c)
    words = a["narration"].strip().replace('"', "'")
    if not words:
        return a["prompt"]
    return (f"{a['prompt']}\n\nNarration: {a['style'] or 'a narrator'} says, clearly and at a natural pace: \"{words}\" "
            "No other speech.")


AI_VIDEO_HOW = """### Make a short AI video (optional)
Three steps: **1.** write the prompt (and edit it), **2.** write the narration, **3.** make the clip: Gemini creates the
picture, the sound and the narrator's voice together. The clip is short (3-15 seconds), so think of it as one strong shot
for your campaign, with one or two sentences of narration.

**Cost:** Gemini charges about 7 cents per second of video to your **Gemini API key** (an 8-second clip about 56
cents; every change costs the same again). Making video needs **billing turned on** for that key: add
GEMINI_API_KEY="your-key" to the .env file. A Google AI Pro subscription does not include the API; one team member's key
is enough. No Gemini key? Use another web tool (list below) and upload the clip; or skip this tab."""
AI_VIDEO_TOOLS_MD = """| Tool | Website |
|---|---|
| Google Gemini or Flow (Veo): video needs a Google AI Pro subscription | gemini.google.com, labs.google/flow |
| Kling AI | klingai.com |
| Runway | runwayml.com |
| Luma Dream Machine | lumalabs.ai |
| Pika | pika.art |
| Hailuo (MiniMax) | hailuoai.video |
| Dreamina (CapCut) | dreamina.capcut.com |

Free credits, prices and limits change often: check them before you pay. Read the tool's terms too: can the video be
used commercially, and does it carry a watermark? Do not upload photos of people without their permission."""


# ════════════════════════════════════════════════════════════════════════════
# 5. Evaluate: the team scores each campaign, then compares them
# ════════════════════════════════════════════════════════════════════════════
def parts_done(c):
    parts = ["Message"] if c and c["message"].strip() else []
    if c and picked(c):
        parts.append("Images")
    if audio_ad_file(c):
        parts.append("Audio ad")
    if ai_video_file(c):
        parts.append("Video")
    return parts


EVAL_COLS = ["Part", "Criterion", "What a 5 looks like", "Our score (1-5)", "Our comment"]


def eval_rows(c):
    """One row per criterion of the parts this campaign has, with the team's saved score and comment."""
    old = {(r["part"], r["criterion"]): r for r in (c or {}).get("eval", {}).get("rows", [])}
    return [{"part": p, "criterion": n, "my_score": old.get((p, n), {}).get("my_score", ""),
             "my_comment": old.get((p, n), {}).get("my_comment", "")} for p, n, _ in CRITERIA if p in parts_done(c)]


def eval_df(c):
    desc = {(p, n): d for p, n, d in CRITERIA}
    rows = [[r["part"], r["criterion"], desc[(r["part"], r["criterion"])], r["my_score"], r["my_comment"]]
            for r in eval_rows(c)]
    return pd.DataFrame(rows or [["", "", "", "", ""]], columns=EVAL_COLS)


def missing_parts(c):
    return [p for p in REQUIRED_PARTS if p not in parts_done(c)]


def evaluated(c):
    """A campaign counts when it has the message, the images and the audio ad, and every row has the team's score."""
    rows = eval_rows(c)
    return not missing_parts(c) and bool(rows) and all(str(r["my_score"]).strip() for r in rows)


def progress_md():
    n = sum(evaluated(c) for c in DATA["campaigns"])
    names = ", ".join(c["title"] for c in DATA["campaigns"] if evaluated(c)) or "none yet"
    tick = "✅" if n >= MIN_CAMPAIGNS else "⏳"
    return (f"{tick} **Campaigns evaluated: {n} of at least {MIN_CAMPAIGNS}** ({names}). A campaign counts when every "
            "row has your score. Use **Start a new campaign** at the top for the next one."
            + (f" The current campaign still needs: **{', '.join(missing_parts(campaign()))}**."
               if campaign() and missing_parts(campaign()) else ""))


def df_rows(df):
    if df is None:
        return []
    return [[("" if pd.isna(v) else str(v)).strip() for v in row] for row in df.values.tolist()]


# ════════════════════════════════════════════════════════════════════════════
# Results file and download
# ════════════════════════════════════════════════════════════════════════════
def report_html(c):
    e = lambda x: html.escape(str(x))
    imgs = "".join(f"<figure><img src='{data_url(im['file'], 360)}'><figcaption>{e(im['idea'])}</figcaption></figure>"
                   for im in picked(c))
    rows = "".join(f"<tr><td>{e(r['part'])}</td><td>{e(r['criterion'])}</td><td>{e(r['my_score'] or '-')}</td>"
                   f"<td>{e(r['my_comment'])}</td></tr>" for r in eval_rows(c))
    ad = audio_ad(c)
    ad_html = (f"<p>{e(ad['placement'])}, {ad['seconds']:.0f} seconds. Voice: {e(ad['voice'])}: {e(ad['style'])}. "
               "(The recording is in the download.)</p>" f"<pre>{e(ad['script'])}</pre>"
               if audio_ad_file(c) else "<p><i>Not recorded yet.</i></p>")
    models_li = "".join(f"<li>{e(p)}: {e(m)}</li>" for p, m in models_used(c)) or "<li>-</li>"
    a = ai_video(c)
    aiv = (f"<p>Tool: {e(a['tool'] or '-')}. (The clip is in the download.)</p><p><b>Prompt:</b></p><pre>{e(a['prompt'])}</pre>"
           f"<p><b>Narration</b> ({e(a['style'])}): {e(a['narration'] or 'none')}</p>"
           f"<p><b>Our notes:</b> {e(a['notes'] or '-')}</p>" if ai_video_file(c) else "<p><i>Not made (optional).</i></p>")
    return f"""<h2>{e(c['title'])}</h2><p><i>Created {e(c['created'])}</i></p>
<h3>1. Purpose and facts</h3><p>{e(c['purpose'])}</p><p>Audience: {e(c['audience'] or '-')}. Channel: {e(c['channel'])}.
Tone: {e(c['tone'])}. Document: {e(c['doc_name'] or 'none')}.</p>
<h3>2. Message</h3><pre>{e(c['message'])}</pre>
<h3>3. Chosen images</h3><div class='thumbs'>{imgs or '<i>None chosen.</i>'}</div>
<h3>4. Audio ad</h3>{ad_html}
<h3>5. Video (optional)</h3>{aiv}
<h3>6. Models used</h3><ul>{models_li}</ul>
<h3>7. Our evaluation</h3><table><tr><th>Part</th><th>Criterion</th><th>Our score (1-5)</th><th>Our comment</th></tr>{rows}</table>"""


def write_report():
    body = "".join(report_html(c) + "<hr>" for c in DATA["campaigns"] if c["message"].strip())
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Campaign Studio results</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;max-width:1000px;margin:24px auto;padding:0 16px;line-height:1.45}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccc;padding:5px;text-align:left;vertical-align:top}}
pre{{background:#f5f5f5;padding:10px;white-space:pre-wrap}}.thumbs{{display:flex;flex-wrap:wrap;gap:8px}}
figure{{margin:0;width:220px}}figure img{{width:220px;border-radius:6px}}figcaption{{font-size:12px;color:#555}}</style></head><body>
<h1>Campaign Studio results</h1><p>Created {datetime.now():%Y-%m-%d %H:%M}. The models that wrote and drew each part
are listed in each campaign (section 6). Evaluated by the team.</p>
<h2>Comparing our campaigns</h2><p>{html.escape(DATA['comparison'] or '-')}</p>{body or '<p><i>No campaigns yet.</i></p>'}
</body></html>"""
    REPORT_FILE.write_text(page, encoding="utf-8")
    return str(REPORT_FILE)


def everything_zip(c):
    out = camp_dir(c) / f"{re.sub(r'[^A-Za-z0-9]+', '_', c['title']).strip('_')[:40] or 'campaign'}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("message.txt", c["message"])
        for k, im in enumerate(picked(c), 1):
            z.write(im["file"], f"image_{k}.png")
        if audio_ad_file(c):
            z.write(audio_ad_file(c), "audio_ad.wav")
            z.writestr("audio_ad_script.txt", audio_ad(c)["script"])
        if ai_video_file(c):
            z.write(ai_video_file(c), "video" + Path(ai_video_file(c)).suffix.lower())
            z.writestr("video_prompt.txt", ai_video(c)["prompt"] + "\n\nNarration:\n" + ai_video(c)["narration"])
        z.write(write_report(), "my_campaign_results.html")
    return str(out)


# ════════════════════════════════════════════════════════════════════════════
# Screen helpers and handlers
# ════════════════════════════════════════════════════════════════════════════
def choices():
    return [(f"{k + 1}. {c['title']} ({c['created']})", k) for k, c in enumerate(DATA["campaigns"])]


def header(c):
    if not c:
        return "*No campaign yet: describe one in tab 1.*"
    n = len(picked(c))
    return (f"**Current campaign: {c['title']}** · message: {'drafted' if c['message'] else 'not yet'} · images chosen: {n} "
            f"· audio ad: {'recorded' if audio_ad_file(c) else 'not yet'} "
            f"· video (optional): {'made' if ai_video_file(c) else 'not yet'}")


def gallery(c):
    return [(im["file"], f"{'✅ ' if im.get('picked') else ''}Image {k + 1}: {im['idea']} ({image_model_names(im)})")
            for k, im in enumerate((c or {}).get("images", [])) if Path(im["file"]).exists()]


def image_labels(c):
    return [f"Image {k + 1}: {im['idea']}" for k, im in enumerate((c or {}).get("images", []))]


def picked_labels(c):
    return [f"Image {k + 1}: {im['idea']}" for k, im in enumerate((c or {}).get("images", [])) if im.get("picked")]


def label_index(label):
    m = re.match(r"Image (\d+)", str(label or ""))
    return int(m.group(1)) - 1 if m else None


def show_all():
    """Every component that shows the current campaign (the order matches ALL in build)."""
    c = campaign()
    labels = image_labels(c)
    return [header(c), gr.update(choices=choices(), value=DATA["current"]),
            (c or {}).get("purpose", ""), (c or {}).get("audience", ""), (c or {}).get("channel", "Instagram post"),
            (c or {}).get("tone", "Friendly"), f"📄 Using: **{c['doc_name']}**" if c and c["doc_name"] else "",
            (c or {}).get("message", ""),
            (c or {}).get("photo") or None, gallery(c), gr.update(choices=labels, value=picked_labels(c)),
            gr.update(choices=labels, value=labels[selected_image(c, len(labels))] if labels else None),
            eval_df(c), progress_md(), DATA["comparison"],
            ai_video(c)["prompt"] if c else "", ai_video(c)["tool"] or None if c else None,
            ai_video_file(c), ai_video(c)["notes"] if c else "",
            f"💡 {ai_video(c)['tip']}" if c and ai_video(c)["tip"] else "",
            gr.update(choices=["(no starting image)"] + picked_labels(c), value="(no starting image)"),
            ai_video(c)["seconds"] if c else 8, ai_video(c)["narration"] if c else "",
            ai_video(c)["style"] if c else AIV_DEFAULT["style"], full_prompt(c) if c else "",
            ai_video(c)["shape"] if c else list(VIDEO_SHAPES)[0],
            audio_ad(c)["placement"] if c else AD_DEFAULT["placement"], audio_ad(c)["length"] if c else 30,
            audio_ad(c)["script"] if c else "", audio_ad(c)["voice"] if c else "coral",
            audio_ad(c)["style"] if c else AD_DEFAULT["style"], audio_ad_file(c),
            gr.update(value="🎬 Start over: a new clip from Steps 1-2" if gemini_made(c) else "🎬 Make the clip with Gemini"),
            gr.update(visible=gemini_made(c))] + [chosen(c, step) for step in STEPS] + [
            models_md(c), photo_use_note(c, chosen(c, "image"))]


def gemini_made(c):
    """True when the current clip was made by Gemini, so it can be changed with a prompt."""
    return bool(c and ai_video(c)["interaction_id"] and ai_video_file(c))


def need(c, what="a campaign"):
    if not c:
        return f"First describe {what} in tab 1."
    return no_key()


# 1. message
VIEW = {"id": None, "image": 0}    # the image picked under "Change or remove one image", kept across refreshes


def selected_image(c, n):
    """The index of the image to show in tab 2's picker: the one the team last picked in this campaign."""
    if not c or VIEW["id"] != c["id"]:
        return 0
    return max(0, min(VIEW["image"], n - 1))


def on_new():
    new_campaign()
    save()
    return ["🆕 New campaign. Describe it below."] + show_all()


PENDING_DELETE = {"id": None, "time": 0.0}       # deleting takes two clicks, so one stray click cannot lose work


def on_delete():
    import time
    c = campaign()
    if not c:
        return ["There is no campaign to delete."] + show_all()
    if PENDING_DELETE["id"] != c["id"] or time.time() - PENDING_DELETE["time"] > 15:
        PENDING_DELETE.update(id=c["id"], time=time.time())
        return [f"⚠️ Delete **{c['title']}** with its message, images, video and evaluation? This cannot be undone. "
                "**Click Delete again within 15 seconds to confirm.**"] + show_all()
    PENDING_DELETE.update(id=None, time=0.0)
    DATA["campaigns"].remove(c)
    shutil.rmtree(MEDIA / c["id"], ignore_errors=True)
    DATA["current"] = len(DATA["campaigns"]) - 1 if DATA["campaigns"] else None
    save()
    rest = f" Now working on: {campaign()['title']}." if campaign() else " Click **Start a new campaign** to begin another."
    return [f"🗑️ Deleted **{c['title']}**.{rest}"] + show_all()


def on_pick(k):
    if k is not None and k != "":
        DATA["current"] = int(k)
        save()
    return ["Now working on: " + (campaign() or {}).get("title", "")] + show_all()


def on_doc(f):
    c = campaign() or new_campaign()
    if not f:
        c["doc_name"], c["doc_text"] = "", ""
        save()
        return "Document removed."
    try:
        c["doc_text"], c["doc_name"] = read_document(f), Path(f).name
    except Exception as e:
        return f"⚠️ Could not read that file: {e}"
    save()
    return f"📄 Using: **{c['doc_name']}** ({len(c['doc_text']):,} characters). The AI uses only its facts and the purpose."


def on_draft(purpose, audience, channel, tone, model=WRITER_MODEL, progress=gr.Progress()):
    c = campaign() or new_campaign()
    if (k := no_key()):
        return [k] + show_all()
    if not purpose.strip():
        return ["✍️ Describe the purpose of the campaign first."] + show_all()
    c.update(purpose=purpose.strip(), audience=audience.strip(), channel=channel, tone=tone)
    remember_choice(c, "message", model)
    progress(0.3, desc=f"{model} is drafting your message...")
    try:
        text, title, missing = draft_message(c, model=model)
    except Exception as e:
        return [friendly(e)] + show_all()
    c["message"], c["title"] = text, title or c["title"]
    note_model(c, "message_models", model, fresh=True)
    save()
    note = (f"✅ **Drafted by {model}** below. Read it; edit it directly or ask the AI to revise it; then click **Save my edits** "
            "at the bottom.")
    if missing:
        note += (" ⚠️ The AI did not have these facts and left placeholders like **[ADD: …]** for you to fill in: "
                 + ", ".join(missing) + ".")
    return [note] + show_all()


def on_save_message(text):
    c = campaign()
    if not c:
        return "First describe a campaign."
    c["message"] = text
    save()
    left = re.findall(r"\[ADD:[^\]]*\]", text)
    return "✅ Saved." + (f" Still to fill in: {', '.join(left)}." if left else "")


def on_revise(text, request, model=WRITER_MODEL, progress=gr.Progress()):
    c = campaign()
    if (k := need(c)):
        return [k, request] + show_all()
    if (text or "").strip():
        c["message"] = text          # revise what is in the box now, including edits not saved yet
    if not c["message"].strip():
        return ["Click **Draft the message** first; then you can ask the AI to revise it.", request] + show_all()
    if not (request or "").strip():
        return ["Describe the change in the box first, for example: *shorter*.", request] + show_all()
    remember_choice(c, "message", model)
    progress(0.3, desc=f"{model} is revising the message...")
    try:
        text, title, _ = draft_message(c, request.strip(), model)
    except Exception as e:
        return [friendly(e), request] + show_all()
    c["message"] = text
    note_model(c, "message_models", model)
    save()
    return [f"✅ Revised by {model}.", ""] + show_all()


# 2. images
def on_photo(f):
    c = campaign() or new_campaign()
    if not f:
        c["photo"] = ""
        save()
        return "Product photo removed."
    from PIL import Image
    out = camp_dir(c) / "product_photo.png"
    im = Image.open(f).convert("RGB"); im.thumbnail((1536, 1536)); im.save(out)
    c["photo"] = str(out)
    save()
    return ("✅ Product photo saved. Use only a photo you took or have permission to use. " +
            photo_use_note(c, chosen(c, "image")))


def image_key_problem(model):
    """A message if the chosen image model needs a key that is missing."""
    if IMAGE_MODELS[model]["kind"] == "stability" and not stability_key():
        return ("❌ **STABILITY_API_KEY is missing.** Add STABILITY_API_KEY=\"your-key\" to the .env file in the parent "
                "folder (the key from Module 8, notebook 01), save it, and click again. Or choose GPT Image 2.6.")
    return None


def photo_use_note(c, model):
    """How the chosen image model uses the team's product photo (shown under the image model dropdown)."""
    m = IMAGE_MODELS.get(model, IMAGE_MODELS["gpt_image"])
    if not (c or {}).get("photo"):
        return ""
    if m["photo"] == "reference":
        return "📷 GPT Image 2.6 uses your product photo as a reference picture, so the product stays the same."
    if m["photo"] == "start":
        return (f"📷 {m['name']} starts each image from your product photo (image-to-image): the product may change. "
                "Compare it with GPT Image 2.6.")
    return f"📷 {m['name']} cannot use your product photo: it draws the product from the prompt alone."


def on_make_images(n, style, planner=WRITER_MODEL, model="gpt_image", progress=gr.Progress()):
    c = campaign()
    if (k := need(c)):
        return [k] + show_all()
    if not c["message"].strip():
        return ["Draft the message in tab 1 first: the images are made to fit it."] + show_all()
    if (k := image_key_problem(model)):
        return [k] + show_all()
    remember_choice(c, "planner", planner)
    remember_choice(c, "image", model)
    m = IMAGE_MODELS[model]
    progress(0.1, desc=f"{planner} is planning the images...")
    try:
        ideas = image_ideas(c, int(n), style, planner)
    except Exception as e:
        return [friendly(e)] + show_all()
    progress(0.3, desc=f"Drawing {len(ideas)} images with {m['name']} (about 30-60 seconds)...")
    errors = []

    def one(idea):
        try:
            return {**idea, "file": draw(c, idea["prompt"], model=model), "picked": False, "planner": planner,
                    "models": [model]}
        except Exception as e:
            errors.append(friendly(e))
    with ThreadPoolExecutor(4) as ex:
        made = [x for x in ex.map(one, ideas) if x]
    c["images"] += made
    save()
    msg = (f"✅ Made {len(made)} image(s) with {m['name']} ({m['cost']} each; prompts by {planner}). Tick the ones you "
           "want below, then click **Use the ticked images**.")
    return [msg + ("\n\n" + "\n".join(unique(errors)[:3]) if errors else "")] + show_all()


def on_pick_images(labels):
    c = campaign()
    if not c:
        return ["First describe a campaign."] + show_all()
    chosen = {label_index(x) for x in labels or []}
    for k, im in enumerate(c["images"]):
        im["picked"] = k in chosen
    save()
    return [f"✅ {len(chosen)} image(s) chosen for the campaign and the video."] + show_all()


def on_view_image(label):
    c = campaign()
    k = label_index(label)
    if not c or k is None or k >= len(c["images"]):
        return None, ""
    VIEW.update(id=c["id"], image=k)
    return c["images"][k]["file"], c["images"][k]["prompt"]


def on_change_image(label, change, model="gpt_image", progress=gr.Progress()):
    c = campaign()
    if (k := need(c)):
        return [k, change] + show_all()
    if (k := image_key_problem(model)):
        return [k, change] + show_all()
    remember_choice(c, "image", model)
    m = IMAGE_MODELS[model]
    i = label_index(label)
    if i is None or i >= len(c["images"]):
        return ["Pick an image first.", change] + show_all()
    im = c["images"][i]
    VIEW.update(id=c["id"], image=i)          # stay on this image after the refresh
    progress(0.3, desc=f"{m['name']} is " + ("changing the image..." if change.strip() else "drawing the image again..."))
    try:
        if change.strip():
            im["file"] = draw(c, change.strip(), src=im["file"], model=model, base_prompt=im["prompt"])
            im["prompt"] += f" Changed: {change.strip()}."
            note_model(im, "models", model)
        else:
            im["file"] = draw(c, im["prompt"], model=model)
            im["models"] = [model]                  # a fresh drawing: only this model made it
    except Exception as e:
        return [friendly(e), change] + show_all()
    save()
    how = "changed" if change.strip() else "drawn again"
    if change.strip() and not m["edit"]:
        how = "drawn again with the change (this model cannot edit a picture, so it made a new one)"
    return [f"✅ Image {i + 1} {how} by {m['name']} ({m['cost']}).", ""] + show_all()


def on_remove_image(label):
    c = campaign()
    if not c:
        return ["First describe a campaign in tab 1."] + show_all()
    i = label_index(label)
    if i is None or i >= len(c["images"]):
        return ["Pick the image to remove first."] + show_all()
    im = c["images"].pop(i)
    VIEW.update(id=c["id"], image=i)          # show the image that moved into its place (or the new last one)
    if Path(im["file"]).parent == camp_dir(c):
        remove(im["file"])
    save()
    return [f"🗑️ Removed image {i + 1} ({im['idea']}). The other images are numbered again."] + show_all()


# 3. audio ad
def on_ad_write(placement, length, current, request, model=WRITER_MODEL, progress=gr.Progress()):
    c = campaign()
    if (k := need(c)):
        return [k, request] + show_all()
    if not c["message"].strip():
        return ["Draft the message in tab 1 first: the audio ad uses its facts.", request] + show_all()
    a = audio_ad(c)
    a.update(placement=placement, length=int(length))
    if current.strip() and request.strip():
        a["script"] = current.strip()
    remember_choice(c, "audio", model)
    revising = bool(current.strip() and request.strip())
    progress(0.3, desc=f"{model} is " + ("revising the script..." if revising else "writing the audio ad..."))
    try:
        script, delivery = write_ad_script(c, current, request.strip(), model)
    except Exception as e:
        return [friendly(e), request] + show_all()
    a["script"] = script or a["script"]
    note_model(a, "writers", model, fresh=not revising)
    if delivery and not (current.strip() and request.strip()):
        a["style"] = delivery
    save()
    return [f"✅ Script by {model} ready below. Read it aloud in your head; edit it directly or ask the AI to change it; then "
            "pick a voice and click **Record the ad**.", ""] + show_all()


def on_ad_revise(placement, length, current, request, model=WRITER_MODEL):
    """Ask the AI to rewrite the script: needs a script to change and a request."""
    c = campaign()
    if c and (current or "").strip():
        audio_ad(c)["script"] = current.strip()      # keep the team's unsaved edits, even if we only show a reminder
        save()
    if not (current or "").strip():
        return ["Click **Write the script** first; then you can ask the AI to change it.", request] + show_all()
    if not (request or "").strip():
        return ["Describe the change in the box first, for example: *more playful*.", request] + show_all()
    return on_ad_write(placement, length, current, request, model)


def on_ad_record(script, voice_name, style, placement, length, progress=gr.Progress()):
    c = campaign()
    if (k := need(c)):
        return [k] + show_all()
    if not (script or "").strip():
        return ["Write the script first (or click **Write the script**)."] + show_all()
    a = audio_ad(c)
    a.update(script=script.strip(), voice=voice_name, style=(style or "").strip() or a["style"],
             placement=placement, length=int(length))
    progress(0.3, desc=f"Recording the ad with the {voice_name} voice...")
    try:
        _, secs = record_ad(c)
    except Exception as e:
        return [friendly(e)] + show_all()
    save()
    note = f"✅ Recorded ({secs:.0f} seconds, about 1 cent). Listen below; change the words, the voice or the delivery and record again."
    if secs > a["length"] + 2:
        note += f" ⚠️ It is longer than {a['length']} seconds: shorten the script, or ask for a faster delivery."
    return [note] + show_all()


# 4. video (optional)
def on_ai_prompt(current, request, seconds, model=WRITER_MODEL, progress=gr.Progress()):
    c = campaign()
    if (k := need(c)):
        return [k, request] + show_all()
    if not c["message"].strip():
        return ["Draft the message in tab 1 first: the video prompt is written to fit it.", request] + show_all()
    a = ai_video(c)
    a["seconds"] = int(seconds)
    if current.strip() and request.strip():
        a["prompt"] = current.strip()
    remember_choice(c, "video", model)
    progress(0.3, desc=f"{model} is " + ("revising the video prompt..." if request.strip() else "writing the video prompt..."))
    try:
        prompt, tip = write_video_prompt(c, current, request.strip(), seconds, model)
    except Exception as e:
        return [friendly(e), request] + show_all()
    a["prompt"] = prompt or a["prompt"]
    note_model(a, "writers", model, fresh=not request.strip())
    a["tip"] = tip or a["tip"]
    save()
    return [f"✅ Prompt by {model} ready below. Read it; edit it directly or ask the AI to change it; then write the narration "
            "in Step 2.", ""] + show_all()


def on_ai_revise(current, request, seconds, model=WRITER_MODEL):
    """Ask the AI to rewrite the video prompt: needs a prompt to change and a request."""
    c = campaign()
    if c and (current or "").strip():
        ai_video(c)["prompt"] = current.strip()      # keep the team's unsaved edits, even if we only show a reminder
        save()
    if not (current or "").strip():
        return ["Click **Write a video prompt** first; then you can ask the AI to change it.", request] + show_all()
    if not (request or "").strip():
        return ["Describe the change in the box first, for example: *slower camera*.", request] + show_all()
    return on_ai_prompt(current, request, seconds, model)


def on_gemini(prompt, narration, style, frame, seconds, progress=gr.Progress()):
    c = campaign()
    if not c:
        return ["First describe a campaign in tab 1."] + show_all()
    if not gemini_key():
        return ["❌ **GEMINI_API_KEY is missing.** Add GEMINI_API_KEY=\"your-key\" to the .env file in the parent folder "
                "(the key needs billing turned on), save it, and click again. Or use another web tool and upload the "
                "clip."] + show_all()
    if not (prompt or "").strip():
        return ["Write the video prompt first (Step 1)."] + show_all()
    a = ai_video(c)
    a.update(prompt=prompt.strip(), seconds=int(seconds), narration=(narration or "").strip(),
             style=(style or "").strip() or a["style"])
    k = label_index(frame)
    img = c["images"][k]["file"] if k is not None and k < len(c["images"]) else None
    progress(0.2, desc=f"Gemini is making a {int(seconds)}-second clip (about 30-90 seconds)...")
    try:
        path, iid = gemini_clip(c, full_prompt(c), img, seconds)
    except Exception as e:
        return [gemini_error(e)] + show_all()
    set_clip(c, path, iid)
    a["tool"] = AI_VIDEO_TOOLS[0]
    save()
    note = f"✅ Clip ready (about {7 * int(seconds)} cents). Watch and listen below. To change it, use **Change this clip** under the video."
    if not a["narration"]:
        note += " (It has no narration: write one in Step 2 and click **Start over** if you want a narrator.)"
    return [note] + show_all()


def on_gemini_change(change, progress=gr.Progress()):
    c = campaign()
    if not c:
        return ["First describe a campaign in tab 1.", change] + show_all()
    a = ai_video(c)
    if not a["interaction_id"]:
        return ["Make a clip with Gemini first (a clip from another tool cannot be changed here).", change] + show_all()
    if not (change or "").strip():
        return ["Describe the change first, for example: slower camera; add a hand lifting the cup.", change] + show_all()
    if not gemini_key():
        return ["❌ GEMINI_API_KEY is missing from the .env file.", change] + show_all()
    progress(0.2, desc="Gemini is changing the clip (about 30-90 seconds)...")
    try:
        path, iid = gemini_clip(c, "", change=change.strip())
    except Exception as e:
        return [gemini_error(e), change] + show_all()
    set_clip(c, path, iid)
    a["notes"] = (a["notes"] + f"\nChanged: {change.strip()}").strip()
    save()
    return ["✅ Clip changed: the new version is below. You can apply another change, or keep this one.", ""] + show_all()


def on_choose(step, model):
    c = campaign()
    if c:
        remember_choice(c, step, model)
        save()
    return photo_use_note(c, model) if step == "image" else None


def on_shape(shape):
    c = campaign()
    if c:
        ai_video(c)["shape"] = shape
        save()


def on_write_narration(prompt, seconds, model=WRITER_MODEL, progress=gr.Progress()):
    c = campaign()
    if (k := need(c)):
        return [k] + show_all()
    if not c["message"].strip():
        return ["Draft the message in tab 1 first."] + show_all()
    a = ai_video(c)
    a.update(prompt=(prompt or "").strip() or a["prompt"], seconds=int(seconds))
    remember_choice(c, "video", model)
    progress(0.3, desc=f"{model} is writing the narration...")
    try:
        text, style = write_narration(c, seconds, model)
    except Exception as e:
        return [friendly(e)] + show_all()
    a["narration"] = text
    note_model(a, "writers", model)
    a["style"] = style or a["style"]
    save()
    return [f"✅ Narration by {model} drafted. Edit the words and the narrator, then make the clip in Step 3."] + show_all()


def on_notes(notes):
    """Save the video notes when the student leaves the box."""
    c = campaign()
    if not c:
        return ""
    ai_video(c)["notes"] = (notes or "").strip()
    save()
    return "✅ Notes saved."


def on_ai_save(prompt, narration, style, tool, notes):
    c = campaign()
    if not c:
        return ["First describe a campaign in tab 1."] + show_all()
    a = ai_video(c)
    a.update(prompt=(prompt or "").strip(), narration=(narration or "").strip(), style=(style or "").strip() or a["style"],
             tool=tool or "", notes=(notes or "").strip())
    save()
    return ["✅ Saved."] + show_all()


def on_ai_upload(f, prompt, tool, notes):
    c = campaign()
    if not c:
        return ["First describe a campaign in tab 1."] + show_all()
    a = ai_video(c)
    a.update(prompt=(prompt or "").strip(), tool="" if tool == AI_VIDEO_TOOLS[0] else tool or "",
             notes=(notes or "").strip())
    if not f:
        set_clip(c, "")
        save()
        return ["AI video removed."] + show_all()
    ext = Path(f).suffix.lower() or ".mp4"
    if ext not in (".mp4", ".mov", ".webm", ".m4v"):
        return [f"⚠️ Please upload an MP4 (or MOV/WebM) video, not a {ext} file."] + show_all()
    mb = Path(f).stat().st_size / 1e6
    if mb > 200:
        return [f"⚠️ This file is {mb:.0f} MB; please upload a clip under 200 MB (download it in a lower quality)."] + show_all()
    out = camp_dir(c) / f"clip_{datetime.now():%H%M%S}{ext}"
    shutil.copy2(f, out)
    set_clip(c, str(out))
    save()
    note = "✅ Clip saved. It is now part of the evaluation in tab 5."
    if not a["tool"]:
        note += " ⚠️ Choose the tool you used, then click **Save**."
    return [note] + show_all()


# 5. evaluate
def save_eval(df, comparison):
    c = campaign()
    DATA["comparison"] = (comparison or "").strip()
    if c:
        rows = {(r[0], r[1]): r for r in df_rows(df) if len(r) > 4}
        c["eval"] = {"rows": [{"part": r["part"], "criterion": r["criterion"],
                               "my_score": rows[(r["part"], r["criterion"])][3] if (r["part"], r["criterion"]) in rows else r["my_score"],
                               "my_comment": rows[(r["part"], r["criterion"])][4] if (r["part"], r["criterion"]) in rows else r["my_comment"]}
                              for r in eval_rows(c)]}
    save()


def on_save_eval(df, comparison):
    save_eval(df, comparison)
    c = campaign()
    todo = [r for r in eval_rows(c) if not str(r["my_score"]).strip()]
    bad = [r for r in eval_rows(c) if str(r["my_score"]).strip() and str(r["my_score"]).strip() not in "12345"]
    note = "✅ Saved." + (f" {len(todo)} row(s) still need your score." if todo else "")
    if bad:
        note += " ⚠️ Scores should be a number from 1 to 5."
    return note, progress_md()


def on_results(df, comparison, message=None, notes=None):
    c = campaign()
    if not c:
        return "No campaign yet.", None, None, progress_md()
    save_eval(df, comparison)
    if message is not None and message.strip():   # keep edits typed in the message and the video notes, even unsaved
        c["message"] = message
    if notes is not None:
        ai_video(c)["notes"] = notes.strip()
    save()
    n = sum(evaluated(x) for x in DATA["campaigns"])
    note = "✅ Your results file and the download are ready below."
    if n < MIN_CAMPAIGNS:
        note += f" ⚠️ So far {n} campaign(s) are fully evaluated; the project asks for at least {MIN_CAMPAIGNS}."
    if missing_parts(c):
        note += f" ⚠️ This campaign still needs: {', '.join(missing_parts(c))}."
    if not DATA["comparison"]:
        note += " ⚠️ Add your comparison of the campaigns before you submit."
    return note, write_report(), everything_zip(c), progress_md()


# ════════════════════════════════════════════════════════════════════════════
# The screen (simple on purpose: tabs, and only text inside the closed "idea" panels)
# ════════════════════════════════════════════════════════════════════════════
IDEA_MESSAGE = f"""**A language model as a copywriter (Modules 5-7).** Your purpose and document become the model's
instructions; the writing model you choose ({WRITER_MODEL} unless you change it) writes the message for the channel
you choose. Each tab has its own model choice, so you can compare models: draft with one, then try another. Two habits of good AI use are built in:
**grounding** (it may use only the facts you give it, a first look at Module 9's "answer from your documents") and
**placeholders** (when a fact is missing, it writes [ADD: …] instead of inventing one). Always check the facts yourself."""
IDEA_IMAGES = """**Text-to-image (Module 8).** A writing model first writes a detailed prompt for each image idea; the image
model you choose then draws it. With GPT Image 2.6, a product photo you upload becomes a **reference picture**, so the
product looks real in every image. Stable Image Ultra (Stability AI, as in notebook 01) can only *start* from the photo
(image-to-image), so the product may change: a good thing to compare. Each image's caption names the model that drew it.
The images contain no words: image models can garble text, and the message carries the words. Changing an image
edits it (like the editing in notebook 03) instead of starting over."""
IDEA_AUDIO = f"""**Text-to-speech (Module 8, notebook 04).** The model first writes the script **for the ear**: short sentences,
the brand name early and again at the end, numbers written the way they are said. Then {TTS_MODEL} turns the words into
speech. You control the **voice** and, with a sentence of instructions, the **delivery** (warm, energetic, calm, a
smile in the voice), as in notebook 04. Audio ads have no pictures, so the words and the voice carry everything: try
two voices or two deliveries and decide which one sells better."""
IDEA_AIVIDEO = """**Text-to-video and image-to-video (Module 8).** A video model works like an image model that also
draws time: it generates a short sequence of frames that move together, so people walk, steam rises and the camera
glides, which still images cannot do. Starting from one of your images (**image-to-video**) keeps the product
looking like yours. The prompt matters even more than for images: describe the action, the camera movement, the light
and the mood. Gemini Omni can also **change** a clip it made: you describe the change, and it keeps the rest.
The model also speaks your **narration** in the clip, timed with the picture. Listen closely: a video model can drop
or change spoken words, a real risk when they include a price or a date. In your report, compare the clip with your
still images: what does motion add, what does it cost, and what went wrong (warped hands or products, changed words)?"""
IDEA_EVAL = """**Evaluating AI-made content.** There is no single right answer for a campaign, so it is judged on criteria,
the way a marketing manager reviews work: is the message on target and accurate, are the images appealing and free of
flaws, is the audio ad clear and memorable, does the video (if you made one) work? Make **at least two campaigns** (for example two purposes, two channels, two audiences, or the same purpose with
different models)
and evaluate each one, then **compare** them: which worked better, and what does that tell you about where AI helps
and where people still need to step in? A person, not the AI, makes the final call."""


def build():
    load()
    with gr.Blocks(title="Campaign Studio") as demo:
        gr.Markdown("# 📣 Campaign Studio\nDescribe a campaign, and AI drafts the **message**, the **images** and an "
                    "**audio ad**, and, if you like, a short **video**. You review and change each one, then **evaluate** it. Work through the tabs in order; "
                    "everything is saved as you go.")
        head = gr.Markdown()
        with gr.Row():
            camp_dd = gr.Dropdown([], label="Select Your Campaigns", scale=3)
            with gr.Column(scale=1):
                new_btn = gr.Button("🆕 Start a new campaign")
                del_btn = gr.Button("🗑️ Delete this campaign", variant="stop")
        top_note = gr.Markdown()

        with gr.Tab("1. Message"):
            with gr.Accordion("📖 The idea", open=False):
                gr.Markdown(IDEA_MESSAGE)
            purpose = gr.Textbox(lines=3, label="The purpose of the campaign: what you promote, to whom, and why",
                                 placeholder="For example: Get local college students to try our new Maple Oat Latte at "
                                             "Harbor Roast; 20% off October 1-7.")
            with gr.Row():
                audience = gr.Textbox(label="Audience (optional)", placeholder="students aged 18-24 near campus", scale=2)
                channel = gr.Dropdown(list(CHANNELS), value="Instagram post", label="Channel")
                tone = gr.Dropdown(TONES, value="Friendly", label="Tone")
            doc = gr.File(label="Optional: a document with the facts (PDF, Word or text), such as a product sheet or menu",
                          file_types=[".pdf", ".docx", ".txt", ".md"], type="filepath")
            doc_note = gr.Markdown()
            with gr.Row(equal_height=True):
                msg_model = gr.Dropdown(WRITER_CHOICES, value=WRITER_MODEL, label="Writing model", scale=1)
                draft_btn = gr.Button("✍️ Draft the message", variant="primary", scale=2)
            msg_out = gr.Markdown()
            message = gr.Textbox(lines=12, label="The message: read it, and edit it directly here")
            gr.Markdown("**Or ask the AI to revise it:** for a bigger change (length, tone, what to mention), describe "
                        "it and click the button. The AI keeps the sentences you typed yourself.")
            with gr.Row(equal_height=True):
                revise = gr.Textbox(show_label=False, container=False, scale=3,
                                    placeholder="for example: shorter; more playful; mention free Wi-Fi")
                revise_btn = gr.Button("🪄 Ask the AI to revise it", scale=1)
            save_msg_btn = gr.Button("💾 Save my edits", variant="primary")
            save_msg_out = gr.Markdown()

        with gr.Tab("2. Images"):
            with gr.Accordion("📖 The idea", open=False):
                gr.Markdown(IDEA_IMAGES)
            with gr.Row():
                photo = gr.Image(type="filepath", label="Optional: a photo of your product", height=200,
                                 sources=["upload"], scale=1)
                with gr.Column(scale=2):
                    style = gr.Textbox(label="Visual style (optional)", placeholder="warm natural-light photography; "
                                       "or flat illustration, bright colors")
                    n_img = gr.Slider(2, 6, value=4, step=1, label="How many images")
                    with gr.Row():
                        plan_model = gr.Dropdown(WRITER_CHOICES, value=WRITER_MODEL,
                                                 label="Writing model (writes the image prompts)")
                        img_model = gr.Dropdown(IMAGE_CHOICES, value="gpt_image",
                                                label="Image model (draws, changes and redraws the images)")
                    img_note = gr.Markdown()
                    img_btn = gr.Button("🎨 Create images", variant="primary")
            photo_note = gr.Markdown()
            img_out = gr.Markdown()
            gal = gr.Gallery(label="Your images (✅ = chosen)", columns=4, height=420, object_fit="contain")
            pick = gr.CheckboxGroup([], label="Tick the images to use in the campaign")
            pick_btn = gr.Button("✅ Use the ticked images", variant="primary")
            gr.Markdown("### Change or remove one image")
            with gr.Row():
                with gr.Column():
                    one = gr.Dropdown([], label="Image")
                    one_img = gr.Image(type="filepath", label="Image", height=300, interactive=False)
                with gr.Column():
                    one_prompt = gr.Textbox(lines=6, label="Its prompt", interactive=False)
                    change = gr.Textbox(lines=2, label="The change (leave empty to draw it again)",
                                        placeholder="for example: make it evening; add a second person")
                    change_btn = gr.Button("🔁 Change or redraw this image")
                    remove_img_btn = gr.Button("🗑️ Remove this image", variant="stop")

        with gr.Tab("3. Audio ad"):
            with gr.Accordion("📖 The idea", open=False):
                gr.Markdown(IDEA_AUDIO)
            gr.Markdown("### The script\nChoose where the ad plays and how long it is, then let the AI write it from your "
                        "message.")
            with gr.Row():
                ad_place = gr.Dropdown(list(AD_PLACEMENTS), value=list(AD_PLACEMENTS)[0], label="Where it plays", scale=2)
                ad_len = gr.Radio([15, 30], value=30, label="Length (seconds)", scale=1)
                ad_model = gr.Dropdown(WRITER_CHOICES, value=WRITER_MODEL, label="Writing model (writes the script)",
                                       scale=1)
            ad_btn = gr.Button("✍️ Write the script", variant="primary")
            ad_out = gr.Markdown()
            ad_script = gr.Textbox(lines=6, label="The script: read it, and edit the words directly here (everything "
                                   "in this box is read aloud)")
            gr.Markdown("**Or ask the AI to change it:** for a bigger change (tone, length, what to stress), describe "
                        "it and click the button. The AI keeps the sentences you typed yourself.")
            with gr.Row(equal_height=True):
                ad_req = gr.Textbox(show_label=False, container=False, scale=3,
                                    placeholder="for example: stress the student discount; more playful; mention the dates twice")
                ad_rev_btn = gr.Button("🪄 Ask the AI to rewrite it", scale=1)
            gr.Markdown("### The voice")
            with gr.Row(equal_height=True):
                ad_voice = gr.Dropdown(VOICES, value="coral", label="Voice", scale=1)
                ad_style = gr.Textbox(label="How it should sound (instructions for the voice)", scale=3)
            ad_rec_btn = gr.Button("🎙️ Record the ad", variant="primary")
            ad_rec_out = gr.Markdown()
            ad_audio = gr.Audio(label="Your audio ad", interactive=False, type="filepath")

        with gr.Tab("4. Video (optional)"):
            with gr.Accordion("📖 The idea", open=False):
                gr.Markdown(IDEA_AIVIDEO)
            gr.Markdown(AI_VIDEO_HOW)
            gr.Markdown("### Step 1. The prompt")
            with gr.Row():
                ai_shape = gr.Radio(list(VIDEO_SHAPES), value=list(VIDEO_SHAPES)[0], label="Shape", scale=1)
                ai_secs = gr.Slider(3, 15, value=8, step=1, label="Clip length (seconds)", scale=1)
                ai_model = gr.Dropdown(WRITER_CHOICES, value=WRITER_MODEL,
                                       label="Writing model (writes the prompt and the narration)", scale=1)
            ai_btn = gr.Button("✍️ Write a video prompt", variant="primary")
            ai_out = gr.Markdown()
            ai_tip = gr.Markdown()
            ai_prompt = gr.Textbox(lines=6, label="The video prompt (the picture and the sound): read it, and edit it "
                                   "directly here", interactive=True)
            gr.Markdown("**Or ask the AI to change it:** describe the change and click the button. The AI keeps the "
                        "sentences you typed yourself.")
            with gr.Row(equal_height=True):
                ai_req = gr.Textbox(show_label=False, container=False, scale=3,
                                    placeholder="for example: a close-up of the latte being poured; slower camera")
                ai_rev_btn = gr.Button("🪄 Ask the AI to rewrite it", scale=1)

            gr.Markdown("### Step 2. The narration\nWhat the narrator says in the clip: one or two short sentences.")
            with gr.Row():
                narr_btn = gr.Button("✍️ Write the narration", scale=1)
                ai_vstyle = gr.Textbox(label="Who speaks, and how", scale=3,
                                       placeholder="for example: a warm, friendly young female narrator")
            narr_out = gr.Markdown()
            ai_narr = gr.Textbox(lines=2, label="The narration: edit the words (keep them short enough for the clip)")
            ai_full = gr.Textbox(lines=4, label="What is sent to the video model (prompt + narration): copy it for "
                                 "another tool", interactive=False)
            ai_save_btn = gr.Button("💾 Save my edits")

            gr.Markdown("### Step 3. Make the clip\nPick a starting image (optional), then click **Make the clip with "
                        "Gemini**. Gemini makes the picture, the sound and the narrator's voice together; the clip appears "
                        "below.")
            with gr.Row(equal_height=True):
                ai_frame = gr.Dropdown(["(no starting image)"], value="(no starting image)",
                                       label="Start from one of your chosen images", scale=2)
                gem_btn = gr.Button("🎬 Make the clip with Gemini", variant="primary", scale=1)
            ai_vid_out = gr.Markdown()
            ai_vid = gr.Video(label="Your AI video", interactive=False, height=480)
            # The change controls are shown only once Gemini has made a clip (see show_all). They start visible on
            # purpose: in Gradio 6.15.1, a component that starts hidden and is hidden again by demo.load can never be
            # shown later; starting visible and letting demo.load hide it avoids that.
            with gr.Column() as change_box:
                gr.Markdown("**Change this clip:** type the change and click **Apply the change**. That's all: "
                            "Gemini makes the changed clip and it replaces the one above (you do not need to "
                            "click anything else). Each change costs about as much as a new clip.")
                with gr.Row(equal_height=True):
                    gem_change = gr.Textbox(show_label=False, scale=3, container=False,
                                            placeholder="for example: slower camera; warmer light; a deeper voice")
                    gem_change_btn = gr.Button("🔁 Apply the change", variant="primary", scale=1)
                gr.Markdown("*To start over instead (for example, different words for the narrator), edit "
                            "Steps 1-2 and click **Start over** at the top of Step 3.*")
            with gr.Accordion("Using another web tool instead?", open=False):
                gr.Markdown("Copy the text from the box *What is sent to the video model* (Step 2) into the tool, "
                            "download the clip (MP4), and upload it here; it appears in **Your AI video** above.")
                ai_upload_btn = gr.UploadButton("📤 Upload a clip (MP4)", file_types=[".mp4", ".mov", ".webm", ".m4v"],
                                                type="filepath")
                gr.Markdown(AI_VIDEO_TOOLS_MD)

            gr.Markdown("### Notes for your report")
            ai_notes = gr.Textbox(lines=3, label="Our notes: what we changed, how many tries it took, what it cost")
            notes_out = gr.Markdown()
            with gr.Row():
                ai_tool = gr.Dropdown(AI_VIDEO_TOOLS, value=None, label="The tool we used", allow_custom_value=True)
                ai_save2_btn = gr.Button("💾 Save the tool and notes")

        with gr.Tab("5. Evaluate"):
            with gr.Accordion("📖 The idea", open=False):
                gr.Markdown(IDEA_EVAL)
            prog = gr.Markdown()
            gr.Markdown("### Evaluate the current campaign\nPick the campaign in the list at the top. Give each criterion "
                        "a score from 1 (poor) to 5 (excellent, ready to publish) and a short comment.")
            ev = gr.Dataframe(eval_df(None), interactive=True, datatype="str", wrap=True,
                              column_widths=["9%", "14%", "30%", "10%", "37%"],
                              label="Fill in Our score (1-5) and Our comment")
            models_note = gr.Markdown()
            gr.Markdown("### Compare your campaigns")
            comparison = gr.Textbox(lines=4, label="Which campaign worked better, and why? If you tried different "
                                    "models, how did they differ? Where did the AI help most, and where did you have "
                                    "to step in?")
            save_ev_btn = gr.Button("💾 Save our evaluation", variant="primary")
            save_ev_out = gr.Markdown()
            gr.Markdown("### Submit\nThe **results file** has every campaign (purpose, message, chosen images, the "
                        "audio ad script, the "
                        "video's prompt and narration if you made one, and your evaluation) and your comparison. The "
                        "**download** adds the current campaign's message, images, audio ad and video.")
            res_btn = gr.Button("📄 Create my results file and download", variant="primary")
            res_out = gr.Markdown()
            with gr.Row():
                res_file = gr.File(label="my_campaign_results.html")
                zip_file = gr.File(label="Campaign download (.zip)")

        with gr.Tab("Quit"):
            gr.Markdown("When you are done, click **Quit** to stop the app and its public link. Everything is saved in "
                        "my_campaign.json and the my_campaign_files folder.")
            quit_btn = gr.Button("⏹ Quit the app", variant="stop")
            quit_note = gr.Markdown()
            quit_btn.click(lambda: (threading.Timer(1, demo.close).start(), "The app has stopped. You can close this tab.")[1],
                           None, quit_note)

        ALL = [head, camp_dd, purpose, audience, channel, tone, doc_note, message, photo, gal, pick, one,
               ev, prog, comparison,
               ai_prompt, ai_tool, ai_vid, ai_notes, ai_tip, ai_frame, ai_secs, ai_narr, ai_vstyle, ai_full, ai_shape,
               ad_place, ad_len, ad_script, ad_voice, ad_style, ad_audio, gem_btn, change_box,
               msg_model, plan_model, img_model, ad_model, ai_model, models_note, img_note]   # STEPS order, then notes
        # Slow actions first show a "working" line at once (so every click visibly does something), then the result.
        new_btn.click(on_new, None, [top_note] + ALL, show_progress_on=top_note)
        del_btn.click(on_delete, None, [top_note] + ALL, show_progress_on=top_note)
        camp_dd.input(on_pick, camp_dd, [top_note] + ALL, show_progress_on=top_note)
        doc.upload(on_doc, doc, doc_note)
        doc.clear(lambda: on_doc(None), None, doc_note)
        draft_btn.click(lambda: '⏳ Drafting your message (about 10-20 seconds)...', None, msg_out, queue=False).then(on_draft, [purpose, audience, channel, tone, msg_model], [msg_out] + ALL, show_progress_on=msg_out)
        save_msg_btn.click(on_save_message, message, save_msg_out)
        message.blur(on_save_message, message, save_msg_out)   # save typed edits when the student leaves the box
        revise_btn.click(lambda: '⏳ Revising the message...', None, msg_out, queue=False).then(on_revise, [message, revise, msg_model], [msg_out, revise] + ALL, show_progress_on=msg_out)

        photo.upload(on_photo, photo, photo_note)
        photo.clear(lambda: on_photo(None), None, photo_note)
        img_btn.click(lambda: '⏳ Drawing your images (about 30-60 seconds)...', None, img_out, queue=False).then(on_make_images, [n_img, style, plan_model, img_model], [img_out] + ALL, show_progress_on=img_out)
        pick_btn.click(on_pick_images, pick, [img_out] + ALL, show_progress_on=img_out)
        one.change(on_view_image, one, [one_img, one_prompt])
        remove_img_btn.click(on_remove_image, one, [img_out] + ALL, show_progress_on=img_out).then(
            on_view_image, one, [one_img, one_prompt])
        change_btn.click(lambda: '⏳ Changing the image (about 20-40 seconds)...', None, img_out, queue=False).then(on_change_image, [one, change, img_model], [img_out, change] + ALL, show_progress_on=img_out).then(
            on_view_image, one, [one_img, one_prompt])

        ad_btn.click(lambda: '⏳ Writing the audio ad...', None, ad_out, queue=False).then(lambda p, n, m: on_ad_write(p, n, "", "", m), [ad_place, ad_len, ad_model], [ad_out, ad_req] + ALL,
                     show_progress_on=ad_out)
        ad_rev_btn.click(lambda: '⏳ Revising the script...', None, ad_out, queue=False).then(on_ad_revise, [ad_place, ad_len, ad_script, ad_req, ad_model], [ad_out, ad_req] + ALL, show_progress_on=ad_out)
        ad_rec_btn.click(lambda: '⏳ Recording the ad (about 10-20 seconds)...', None, ad_rec_out, queue=False).then(on_ad_record, [ad_script, ad_voice, ad_style, ad_place, ad_len], [ad_rec_out] + ALL,
                         show_progress_on=ad_rec_out)

        ai_shape.input(on_shape, ai_shape, None)
        for step, dd in zip(STEPS, [msg_model, plan_model, img_model, ad_model, ai_model]):
            dd.input(lambda m, step=step: on_choose(step, m), dd, img_note if step == "image" else None)
        ai_btn.click(lambda: '⏳ Writing the video prompt...', None, ai_out, queue=False).then(lambda n, m: on_ai_prompt("", "", n, m), [ai_secs, ai_model], [ai_out, ai_req] + ALL, show_progress_on=ai_out)
        ai_rev_btn.click(lambda: '⏳ Revising the video prompt...', None, ai_out, queue=False).then(on_ai_revise, [ai_prompt, ai_req, ai_secs, ai_model], [ai_out, ai_req] + ALL, show_progress_on=ai_out)
        ai_save_btn.click(on_ai_save, [ai_prompt, ai_narr, ai_vstyle, ai_tool, ai_notes], [narr_out] + ALL, show_progress_on=narr_out)
        ai_save2_btn.click(on_ai_save, [ai_prompt, ai_narr, ai_vstyle, ai_tool, ai_notes], [ai_vid_out] + ALL, show_progress_on=ai_vid_out)
        ai_notes.blur(on_notes, ai_notes, notes_out)
        gem_btn.click(lambda: '⏳ **Gemini is making your clip: this takes about 30-90 seconds.** The clip appears below when it is ready.', None, ai_vid_out, queue=False).then(on_gemini, [ai_prompt, ai_narr, ai_vstyle, ai_frame, ai_secs], [ai_vid_out] + ALL, show_progress_on=ai_vid_out)
        gem_change_btn.click(lambda: '⏳ **Gemini is changing your clip: about 30-90 seconds.** The new clip appears below when it is ready.', None, ai_vid_out, queue=False).then(on_gemini_change, gem_change, [ai_vid_out, gem_change] + ALL, show_progress_on=ai_vid_out)
        narr_btn.click(lambda: '⏳ Writing the narration...', None, narr_out, queue=False).then(on_write_narration, [ai_prompt, ai_secs, ai_model], [narr_out] + ALL, show_progress_on=narr_out)
        ai_upload_btn.upload(on_ai_upload, [ai_upload_btn, ai_prompt, ai_tool, ai_notes], [ai_vid_out] + ALL,
                             show_progress_on=ai_vid_out)

        save_ev_btn.click(on_save_eval, [ev, comparison], [save_ev_out, prog])
        res_btn.click(lambda: '⏳ Creating your results file and download...', None, res_out, queue=False).then(on_results, [ev, comparison, message, ai_notes], [res_out, res_file, zip_file, prog])

        # Each action refreshes every box of the campaign; show_progress_on keeps the progress bar on its status line.
        # A page shows the values from when the app started; refresh from the saved project whenever it is (re)opened.
        demo.load(lambda: (load(), show_all())[1], None, ALL, show_progress="hidden")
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
        demo.launch(show_error=True, **options)
        hub_link_message(url)
    else:
        demo.launch(share=share, show_error=True)
    return demo
