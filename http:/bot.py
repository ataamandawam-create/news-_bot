رشيد:
import os
import re
import time
import subprocess
from urllib.parse import quote
import feedparser
import trafilatura
import requests
import numpy as np
import scipy.io.wavfile
import torch
import uroman as ur
from transformers import VitsModel, AutoTokenizer
from google import genai

TELEGRAM_BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
TELEGRAM_CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

GLOBAL_QUERY = quote(
    "(weather OR climate OR storm OR flood OR drought OR earthquake OR volcano OR heatwave OR glacier OR snowfall OR geography) when:2d"
)

RSS_FEEDS = {
    "دۇنيا ھاۋا-كىلىمات خەۋەرلىرى": f"https://news.google.com/rss/search?q={GLOBAL_QUERY}&hl=en-US&gl=US&ceid=US:en",
    "BBC Environment": "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml",
    "The Guardian Climate": "https://www.theguardian.com/environment/climate-crisis/rss",
    "NASA Earth Observatory": "https://earthobservatory.nasa.gov/feeds/earth-observatory.rss",
    "Phys.org Earth": "https://phys.org/rss-feed/earth-news/",
    "ReliefWeb Disasters": "https://reliefweb.int/disasters/rss.xml",
}

GEO_CLIMATE_KEYWORDS = [
    "weather", "climate", "rain", "rainfall", "snow", "storm", "cyclone", "hurricane",
    "typhoon", "tornado", "drought", "flood", "heatwave", "temperature", "cold",
    "earthquake", "seismic", "tsunami", "volcano", "eruption", "landslide",
    "glacier", "iceberg", "arctic", "antarctic", "sea level", "ocean", "river",
    "lake", "desert", "desertification", "wildfire", "forest", "ecosystem",
    "geography", "geology", "monsoon", "el nino", "la nina", "emissions", "warming"
]

SPACE_SKIP_KEYWORDS = ["exoplanet", "galaxy", "black hole", "mars rover", "jupiter", "saturn", "milky way"]

MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
]

client = genai.Client(api_key=GEMINI_API_KEY)
HISTORY_FILE = "sent_urls.txt"

tts_model = None
tts_tokenizer = None
uroman_conv = None


def load_tts():
    global tts_model, tts_tokenizer, uroman_conv
    if tts_model is None:
        print("Loading Uyghur TTS model...")
        tts_tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-uig")
        tts_model = VitsModel.from_pretrained("facebook/mms-tts-uig")
        uroman_conv = ur.Uroman()


def clean_text_for_tts(text):
    text = re.sub(r"https?://\S+", "", text)
    text = text.replace("\n", ". ")
    text = re.sub(r"[^\u0600-\u06FFa-zA-Z0-9\s.,،؛!؟\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:900]


def send_telegram_voice(text, title="دۇنيا كىلىمات خەۋىرى"):
    try:
        clean_text = clean_text_for_tts(text)
        if len(clean_text) < 10:
            return

        load_tts()
        roman_text = uroman_conv.romanize_string(clean_text, lcode="uig")
        if not roman_text.strip():
            return

        inputs = tts_tokenizer(roman_text, return_tensors="pt")
        with torch.no_grad():
            output = tts_model(**inputs).waveform

        waveform = output.squeeze().cpu().numpy()
        waveform_int16 = np.int16(np.clip(waveform, -1.0, 1.0) * 32767)
        scipy.io.wavfile.write("voice.wav", rate=tts_model.config.sampling_rate, data=waveform_int16)

        ogg_ok = subprocess.run(
            ["ffmpeg", "-y", "-i", "voice.wav", "-c:a", "libopus", "-b:a", "32k", "voice.ogg"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode == 0

        if ogg_ok and os.path.exists("voice.ogg"):
            with open("voice.ogg", "rb") as f:
                resp = requests.post(
                    f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendVoice",
                    data={"chat_id": TELEGRAM_CHAT_ID},
                    files={"voice": f},
                    timeout=60,
                )
            if resp.status_code == 200:
                return
            print("Telegram sendVoice error:", resp.text)

mp3_ok = subprocess.run(
            ["ffmpeg", "-y", "-i", "voice.wav", "-b:a", "64k", "voice.mp3"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode == 0
        audio_file = "voice.mp3" if mp3_ok and os.path.exists("voice.mp3") else "voice.wav"
        with open(audio_file, "rb") as f:
            resp = requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendAudio",
                data={"chat_id": TELEGRAM_CHAT_ID, "title": title[:60]},
                files={"audio": f},
                timeout=60,
            )
        if resp.status_code != 200:
            print("Telegram sendAudio error:", resp.text)
    except Exception as e:
        print(f"TTS error: {e}")


def load_sent_urls():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    return []


def save_sent_urls(urls):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        for url in urls[-500:]:
            f.write(url + "\n")


def is_world_geo_climate(title, summary):
    text = f"{title} {summary}".lower()
    if any(s in text for s in SPACE_SKIP_KEYWORDS):
        return False
    return any(g in text for g in GEO_CLIMATE_KEYWORDS)


def send_telegram_message(text):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    resp = requests.post(
        url,
        json={"chat_id": TELEGRAM_CHAT_ID, "text": text[:4000]},
        timeout=30,
    )
    if resp.status_code != 200:
        print("Telegram error:", resp.text)
        return False
    return True


def analyze_and_summarize(source_name, title, article_text):
    prompt = f"""
سەن دۇنيادىكى دۆلەتلەرنىڭ جۇغراپىيەسى، ھاۋا رايى، كىلىمات ئۆزگىرىشى ۋە تەبىئىي ھادىسىلىرىنى كۆزىتىدىغان مۇتەخەسسىس.

تۆۋەندىكى خەۋەرنى تەكشۈر:
- ئەگەر بۇ خەۋەر يەر شارىدىكى دۆلەت ياكى رايونلارنىڭ جۇغراپىيەسى، ھاۋا رايى (بوران، يامغۇر، قار، ئىسسىق-سوغۇق)، كىلىمات ئۆزگىرىشى، سۇ-دەريا، مۇزلۇق، يەر تەۋرەش، يانار تاغ ياكى تەبىئىي ئاپەتلىرىگە مۇناسىۋەتلىك بولمىسا (مەسىلەن پەقەت ئالەم بوشلۇقى، تېببىي دورا، تەنتەربىيە ياكى سىياسەت بولسا)، پەقەت بىرلا سۆز ياز: SKIP

- ئەگەر مۇناسىۋەتلىك خەۋەر بولسا، توغرا ۋە راۋان ئەدەبىي ئۇيغۇر تىلىدا تۆۋەندىكى قېلىپ بويىچە ياز:

🏷 تۈرى: (تۆۋەندىكىدىن بىرىنى تاللا: 🌦 ھاۋا رايى ۋە بوران | 🌍 جۇغراپىيە ۋە يەر تۈزۈلۈشى | 🌡 كىلىمات ۋە تەبىئىي ئاپەت)
📍 دۆلەت / رايون: (بۇ ۋەقە ياكى تەتقىقات قايسى دۆلەت ياكى قىتئەگە ئائىت ئىكەنلىكىنى ياز)
📰 ماۋزۇ: (ماۋزۇنى ئۇيغۇرچىغا ئېنىق تەرجىمە قىل)
📌 مۇھىم نۇقتىلار: (ئاساسلىق پاكىتلار، سان-سىفىرلار، تېمپېراتۇرا، كۈچ دەرىجىسى ياكى جۇغراپىيەلىك ئۆزگىرىشلەرنى 3 نۇقتىدا يىغىنچاقلا)
🔍 تەھلىل: (بۇ ھادىسىنىڭ شۇ دۆلەت ياكى دۇنيا كىلىماتى ۋە مۇھىتىغا كۆرسىتىدىغان تەسىرى ھەققىدە 1-2 جۈملە تەھلىل ياز)

مەنبە: {source_name}
ئەسلى ماۋزۇ: {title}
خەۋەر تېكىستى:
{article_text[:8000]}
"""
    last_error = None
    for model_name in MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            if response.text:
                return response.text.strip()
        except Exception as e:
            print(f"Model {model_name} failed: {e}")
            last_error = e
            time.sleep(2)
    raise last_error


def main():
    sent_urls = load_sent_urls()
    sent_set = set(sent_urls)
    sent_count = 0

    for source_name, rss_url in RSS_FEEDS.items():
        print(f"Checking {source_name}...")
        feed = feedparser.parse(rss_url)
        for entry in feed.entries[:10]:
            if sent_count >= 5:
                break

            link = entry.get("link")
            title = entry.get("title", "")
            summary = entry.get("summary", "")
            if not link or link in sent_set:
                continue

            if not is_world_geo_climate(title, summary):
                continue

downloaded = trafilatura.fetch_url(link)
            article_text = trafilatura.extract(downloaded) if downloaded else None
            if not article_text:
                article_text = summary if summary else title

            try:
                result = analyze_and_summarize(source_name, title, article_text)
                if result.upper().startswith("SKIP"):
                    print(f"Skipped unrelated news: {title}")
                    sent_urls.append(link)
                    sent_set.add(link)
                    continue

                msg = f"{result}\n\n🔗 مەنبە ({source_name}): {link}"
                if send_telegram_message(msg):
                    send_telegram_voice(result, title=title)
                    sent_urls.append(link)
                    sent_set.add(link)
                    sent_count += 1
                time.sleep(4)
            except Exception as e:
                print(f"Error processing {link}: {e}")

    save_sent_urls(sent_urls)


if name == "main":
    main()
