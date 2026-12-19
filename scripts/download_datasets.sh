#!/usr/bin/env bash
set -euo pipefail

REPARSE_WIKI=0
ONLY_CONCEPTNET=0
ONLY_M28=0
ONLY_L3=0
INCLUDE_CONCEPTNET=0
INCLUDE_M28=0
INCLUDE_L3=0
for arg in "$@"; do
    case "${arg}" in
        --reparse-wiki) REPARSE_WIKI=1 ;;
        --conceptnet) ONLY_CONCEPTNET=1; INCLUDE_CONCEPTNET=1 ;;
        --m28) ONLY_M28=1; INCLUDE_M28=1 ;;
        --l3) ONLY_L3=1; INCLUDE_L3=1 ;;
        --all) INCLUDE_CONCEPTNET=1; INCLUDE_M28=1; INCLUDE_L3=1 ;;
    esac
done
RUN_BASE=1
if [[ "${ONLY_CONCEPTNET}" == "1" || "${ONLY_M28}" == "1" || "${ONLY_L3}" == "1" ]]; then
    RUN_BASE=0
fi
SIMPLEWIKI_MAX_ARTICLES="${SIMPLEWIKI_MAX_ARTICLES:-60000}"
PTWIKI_MAX_ARTICLES="${PTWIKI_MAX_ARTICLES:-40000}"
ESWIKI_MAX_ARTICLES="${ESWIKI_MAX_ARTICLES:-4000}"
DEWIKI_MAX_ARTICLES="${DEWIKI_MAX_ARTICLES:-4000}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASETS_DIR="${ROOT_DIR}/data/cache/datasets"
ARCHIVE_DIR="${DATASETS_DIR}/archives"
TEXT_DIR="${DATASETS_DIR}/text"
ESC50_DIR="${DATASETS_DIR}/esc50"
COCO_DIR="${DATASETS_DIR}/coco2017"
WN_PT_DIR="${DATASETS_DIR}/wordnet_pt"
CONCEPTNET_DIR="${DATASETS_DIR}/conceptnet"
FLICKR30K_DIR="${DATASETS_DIR}/flickr30k"
SPEECH_CMD_DIR="${DATASETS_DIR}/speech_commands_v2"
LOG_FILE="${DATASETS_DIR}/download.log"
MANIFEST_FILE="${DATASETS_DIR}/MANIFEST.json"

mkdir -p "${ARCHIVE_DIR}" "${TEXT_DIR}" "${ESC50_DIR}" "${COCO_DIR}" "${WN_PT_DIR}" "${CONCEPTNET_DIR}" "${FLICKR30K_DIR}" "${SPEECH_CMD_DIR}"

# Tee stdout/stderr to download.log
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "[$(date -Is)] Starting M17-M19 dataset downloads into ${DATASETS_DIR}"

UA="NeuroaxisResearchBot/0.1 (local educational dataset mirror)"

download_atomic() {
    local url="$1"
    local dest="$2"
    local use_ua="${3:-0}"
    if [[ -f "${dest}" && -s "${dest}" ]]; then
        echo "[skip] Already downloaded: ${dest}"
        return 0
    fi
    local part="${dest}.part"
    echo "[dl] Fetching ${url} -> ${dest}"
    if [[ "${use_ua}" == "1" ]]; then
        curl -fSL -C - --retry 5 --retry-delay 5 --connect-timeout 30 --max-time 0 -A "${UA}" -o "${part}" "${url}"
    else
        curl -fSL -C - --retry 5 --retry-delay 5 --connect-timeout 30 --max-time 0 -o "${part}" "${url}"
    fi
    mv -f "${part}" "${dest}"
    echo "[ok] Saved ${dest} ($(du -h "${dest}" | cut -f1))"
}

if [[ "${RUN_BASE}" == "1" ]]; then
# 1. TinyStories V2 Valid (English narrative text - ~22 MiB)
download_atomic \
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt" \
    "${TEXT_DIR}/tinystories_valid.txt" \
    0

# 2. ESC-50 Audio (~600 MiB)
ESC50_ZIP="${ARCHIVE_DIR}/ESC-50-master.zip"
if [[ -f "${ESC50_DIR}/meta/esc50.csv" ]] && [[ -n "$(ls -A "${ESC50_DIR}/audio" 2>/dev/null || true)" ]]; then
    echo "[skip] ESC-50 already extracted at ${ESC50_DIR}"
else
    download_atomic \
        "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip" \
        "${ESC50_ZIP}" \
        0
    echo "[extract] Unpacking ESC-50 audio and metadata..."
    TMP_ESC="${DATASETS_DIR}/.tmp_esc50"
    rm -rf "${TMP_ESC}"
    mkdir -p "${TMP_ESC}"
    unzip -q -o "${ESC50_ZIP}" "ESC-50-master/audio/*.wav" "ESC-50-master/meta/esc50.csv" -d "${TMP_ESC}"
    rm -rf "${ESC50_DIR}/audio" "${ESC50_DIR}/meta"
    mv "${TMP_ESC}/ESC-50-master/audio" "${ESC50_DIR}/audio"
    mv "${TMP_ESC}/ESC-50-master/meta" "${ESC50_DIR}/meta"
    rm -rf "${TMP_ESC}"
    echo "[ok] ESC-50 ready ($(ls -1 "${ESC50_DIR}/audio" | wc -l) WAV files)"
fi

# 3. COCO 2017 Annotations (~241 MiB zip -> captions_val2017.json, instances_val2017.json)
COCO_ANN_ZIP="${ARCHIVE_DIR}/annotations_trainval2017.zip"
if [[ -f "${COCO_DIR}/annotations/captions_val2017.json" && -f "${COCO_DIR}/annotations/instances_val2017.json" ]]; then
    echo "[skip] COCO 2017 annotations already extracted at ${COCO_DIR}/annotations"
else
    download_atomic \
        "http://images.cocodataset.org/annotations/annotations_trainval2017.zip" \
        "${COCO_ANN_ZIP}" \
        0
    echo "[extract] Unpacking COCO 2017 val2017 annotations..."
    unzip -q -o "${COCO_ANN_ZIP}" "annotations/captions_val2017.json" "annotations/instances_val2017.json" -d "${COCO_DIR}"
    echo "[ok] COCO 2017 annotations ready"
fi

# 4. COCO 2017 Val Images (~778 MiB zip -> val2017/*.jpg)
COCO_VAL_ZIP="${ARCHIVE_DIR}/val2017.zip"
if [[ -d "${COCO_DIR}/val2017" ]] && [[ $(ls -1 "${COCO_DIR}/val2017"/*.jpg 2>/dev/null | wc -l) -ge 4900 ]]; then
    echo "[skip] COCO 2017 val2017 images already extracted ($(ls -1 "${COCO_DIR}/val2017" | wc -l) files)"
else
    download_atomic \
        "http://images.cocodataset.org/zips/val2017.zip" \
        "${COCO_VAL_ZIP}" \
        0
    echo "[extract] Unpacking COCO 2017 val2017 images..."
    unzip -q -o "${COCO_VAL_ZIP}" "val2017/*.jpg" -d "${COCO_DIR}"
    echo "[ok] COCO 2017 val2017 images ready ($(ls -1 "${COCO_DIR}/val2017" | wc -l) JPG files)"
fi

# Helper: Python streaming Wikipedia XML.bz2 parser -> JSONL
parse_wiki_bz2() {
    local bz2_path="$1"
    local out_jsonl="$2"
    local max_articles="$3"
    local label="$4"
    if [[ "${REPARSE_WIKI}" != "1" && -f "${out_jsonl}" && -s "${out_jsonl}" ]]; then
        echo "[skip] ${label} already parsed: ${out_jsonl} ($(wc -l < "${out_jsonl}") articles)"
        return 0
    fi
    echo "[parse] Extracting up to ${max_articles} clean articles from ${bz2_path} -> ${out_jsonl}"
    local tmp_out="${out_jsonl}.part"
    uv run python - "${bz2_path}" "${tmp_out}" "${max_articles}" <<'PYEOF'
import bz2
import json
import re
import sys
import xml.etree.ElementTree as ET

bz2_path, out_path, max_n = sys.argv[1], sys.argv[2], int(sys.argv[3])

RE_COMMENT = re.compile(r'<!--.*?-->', re.S)
RE_REF = re.compile(r'<ref\b[^>]*>.*?</ref>|<ref\b[^>]*/>', re.S | re.I)
RE_TAGS = re.compile(r'<[^>]+>')
RE_TABLE = re.compile(r'\{\|.*?\|\}', re.S)
RE_FILE = re.compile(r'\[\[(?:File|Image|Ficheiro|Imagem|Arquivo|Categoria|Category):[^\]]*(?:\[\[[^\]]*\]\][^\]]*)*\]\]', re.I)
RE_LINK_PIPE = re.compile(r'\[\[[^|\]]+\|([^\]]+)\]\]')
RE_LINK_PLAIN = re.compile(r'\[\[([^\]]+)\]\]')
RE_EXT_LINK = re.compile(r'\[https?://[^\s\]]+\s*([^\]]*)\]')
RE_URL = re.compile(r'https?://\S+')
RE_HEADING = re.compile(r'^=+\s*(.*?)\s*=+$', re.M)
RE_QUOTES = re.compile(r"'{2,5}")
RE_WS = re.compile(r'\s+')

def strip_nested_braces(s: str) -> str:
    out = []
    depth = 0
    i = 0
    n = len(s)
    while i < n:
        if i + 1 < n and s[i] == '{' and s[i + 1] == '{':
            depth += 1
            i += 2
        elif i + 1 < n and s[i] == '}' and s[i + 1] == '}':
            if depth > 0:
                depth -= 1
            i += 2
        else:
            if depth == 0:
                out.append(s[i])
            i += 1
    return ''.join(out)

def clean_wikitext(raw: str) -> str:
    s = RE_COMMENT.sub(' ', raw)
    s = RE_REF.sub(' ', s)
    s = RE_TABLE.sub(' ', s)
    s = strip_nested_braces(s)
    s = RE_FILE.sub(' ', s)
    s = RE_LINK_PIPE.sub(r'\1', s)
    s = RE_LINK_PLAIN.sub(r'\1', s)
    s = RE_EXT_LINK.sub(r'\1', s)
    s = RE_URL.sub(' ', s)
    s = RE_TAGS.sub(' ', s)
    s = RE_HEADING.sub(r'\1.', s)
    s = RE_QUOTES.sub('', s)
    # Remove bullet/list prefixes cleanly
    lines = []
    for line in s.splitlines():
        line = line.lstrip('*#:; ').strip()
        if line:
            lines.append(line)
    s = ' '.join(lines)
    s = RE_WS.sub(' ', s).strip()
    return s

count = 0
with bz2.open(bz2_path, 'rb') as f, open(out_path, 'w', encoding='utf-8') as out:
    context = ET.iterparse(f, events=('end',))
    for event, elem in context:
        tag = elem.tag.rsplit('}', 1)[-1]
        if tag != 'page':
            continue
        ns = ''
        title = ''
        is_redirect = False
        raw_text = ''
        for child in elem:
            ctag = child.tag.rsplit('}', 1)[-1]
            if ctag == 'ns':
                ns = (child.text or '').strip()
            elif ctag == 'title':
                title = (child.text or '').strip()
            elif ctag == 'redirect':
                is_redirect = True
            elif ctag == 'revision':
                for rc in child:
                    if rc.tag.rsplit('}', 1)[-1] == 'text':
                        raw_text = rc.text or ''
                        break
        elem.clear()
        if ns != '0' or is_redirect or not raw_text:
            continue
        if raw_text.lstrip().lower().startswith('#redirect') or raw_text.lstrip().lower().startswith('#redirecionamento'):
            continue
        cleaned = clean_wikitext(raw_text)
        if len(cleaned) < 120:
            continue
        if len(cleaned) > 2000:
            cleaned = cleaned[:2000].rsplit(' ', 1)[0]
        rec = {"title": title, "text": cleaned}
        out.write(json.dumps(rec, ensure_ascii=False) + '\n')
        count += 1
        if count % 2500 == 0:
            print(f"  parsed {count} articles...", flush=True)
        if count >= max_n:
            break
print(f"  done: {count} articles", flush=True)
PYEOF
    mv -f "${tmp_out}" "${out_jsonl}"
    echo "[ok] ${label}: $(wc -l < "${out_jsonl}") articles -> ${out_jsonl}"
}

# 5. Simple English Wikipedia (~345 MiB bz2 -> up to SIMPLEWIKI_MAX_ARTICLES clean articles)
SIMPLE_BZ2="${ARCHIVE_DIR}/simplewiki-latest-pages-articles.xml.bz2"
download_atomic \
    "https://dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-pages-articles.xml.bz2" \
    "${SIMPLE_BZ2}" \
    1
parse_wiki_bz2 "${SIMPLE_BZ2}" "${TEXT_DIR}/simplewiki_en.jsonl" "${SIMPLEWIKI_MAX_ARTICLES}" "Simple English Wikipedia"

# 6. Portuguese Wikipedia Part 1 (clean articles <= PTWIKI_MAX_ARTICLES)
PT_BZ2="${ARCHIVE_DIR}/ptwiki-latest-pages-articles1.xml-p1p105695.bz2"
download_atomic \
    "https://dumps.wikimedia.org/ptwiki/latest/ptwiki-latest-pages-articles1.xml-p1p105695.bz2" \
    "${PT_BZ2}" \
    1
parse_wiki_bz2 "${PT_BZ2}" "${TEXT_DIR}/ptwiki_pt.jsonl" "${PTWIKI_MAX_ARTICLES}" "Portuguese Wikipedia Part 1"

# 7. OpenWordNet-PT (OMW wn-data-por.tab mapped directly to Princeton WordNet 3.0 offsets, CC BY-SA)
download_atomic \
    "https://raw.githubusercontent.com/omwn/omw-data/main/wns/por/wn-data-por.tab" \
    "${WN_PT_DIR}/wn-data-por.tab" \
    0
fi

# 7b. ConceptNet 5.7.0 Assertions (~475 MiB .csv.gz, CC BY-SA 4.0, streamed directly by Rust)
if [[ "${INCLUDE_CONCEPTNET}" == "1" ]]; then
    download_atomic \
        "https://s3.amazonaws.com/conceptnet/downloads/2019/edges/conceptnet-assertions-5.7.0.csv.gz" \
        "${CONCEPTNET_DIR}/conceptnet-assertions-5.7.0.csv.gz" \
        0
fi

# 7c. M28 Multimodal Scale-Up: Flickr30k (~4.1 GiB) + Google Speech Commands v2 (~2.3 GiB)
if [[ "${INCLUDE_M28}" == "1" ]]; then
    download_atomic \
        "https://huggingface.co/datasets/nlphuji/flickr30k/resolve/main/flickr_annotations_30k.csv" \
        "${FLICKR30K_DIR}/flickr_annotations_30k.csv" \
        0
    FLICKR_ZIP="${ARCHIVE_DIR}/flickr30k-images.zip"
    if [[ -d "${FLICKR30K_DIR}/images" ]] && [[ $(find "${FLICKR30K_DIR}/images" -maxdepth 2 -name '*.jpg' 2>/dev/null | wc -l) -ge 30000 ]]; then
        echo "[skip] Flickr30k images already extracted at ${FLICKR30K_DIR}/images"
    else
        download_atomic \
            "https://huggingface.co/datasets/nlphuji/flickr30k/resolve/main/flickr30k-images.zip" \
            "${FLICKR_ZIP}" \
            0
        echo "[extract] Unpacking Flickr30k images into ${FLICKR30K_DIR}/images..."
        mkdir -p "${FLICKR30K_DIR}/images"
        unzip -q -j -o "${FLICKR_ZIP}" "*.jpg" -d "${FLICKR30K_DIR}/images"
        echo "[ok] Flickr30k ready ($(find "${FLICKR30K_DIR}/images" -maxdepth 1 -name '*.jpg' | wc -l) JPG files)"
    fi

    SPEECH_TGZ="${ARCHIVE_DIR}/speech_commands_v0.02.tar.gz"
    if [[ -f "${SPEECH_CMD_DIR}/validation_list.txt" && -f "${SPEECH_CMD_DIR}/testing_list.txt" ]]; then
        echo "[skip] Google Speech Commands v2 already extracted at ${SPEECH_CMD_DIR}"
    else
        download_atomic \
            "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz" \
            "${SPEECH_TGZ}" \
            0
        echo "[extract] Unpacking Google Speech Commands v2 into ${SPEECH_CMD_DIR}..."
        tar -xzf "${SPEECH_TGZ}" -C "${SPEECH_CMD_DIR}"
        echo "[ok] Speech Commands v2 ready ($(find "${SPEECH_CMD_DIR}" -name '*.wav' | wc -l) WAV files)"
    fi
fi

# 7d. M65 Real-World L3 Immersion Wikipedia Shards (Spanish eswiki & German dewiki)
if [[ "${INCLUDE_L3}" == "1" ]]; then
    stream_l3_wiki() {
        local wiki="$1"
        local out_jsonl="$2"
        local max_n="$3"
        local label="$4"
        if [[ "${REPARSE_WIKI}" != "1" && -f "${out_jsonl}" && -s "${out_jsonl}" ]]; then
            echo "[skip] ${label} already present: ${out_jsonl} ($(wc -l < "${out_jsonl}") articles)"
            return 0
        fi
        echo "[dl+parse] Streaming up to ${max_n} clean articles from ${wiki} -> ${out_jsonl}"
        local tmp_out="${out_jsonl}.part"
        uv run python - "${wiki}" "${tmp_out}" "${max_n}" "${UA}" <<'PYEOF'
import bz2
import io
import json
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET

wiki, out_path, max_n, ua = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]

RE_COMMENT = re.compile(r'<!--.*?-->', re.S)
RE_REF = re.compile(r'<ref\b[^>]*>.*?</ref>|<ref\b[^>]*/>', re.S | re.I)
RE_TAGS = re.compile(r'<[^>]+>')
RE_TABLE = re.compile(r'\{\|.*?\|\}', re.S)
RE_FILE = re.compile(r'\[\[(?:File|Image|Archivo|Imagen|Datei|Bild|Categoría|Kategorie|Category):[^\]]*(?:\[\[[^\]]*\]\][^\]]*)*\]\]', re.I)
RE_LINK_PIPE = re.compile(r'\[\[[^|\]]+\|([^\]]+)\]\]')
RE_LINK_PLAIN = re.compile(r'\[\[([^\]]+)\]\]')
RE_EXT_LINK = re.compile(r'\[https?://[^\s\]]+\s*([^\]]*)\]')
RE_URL = re.compile(r'https?://\S+')
RE_HEADING = re.compile(r'^=+\s*(.*?)\s*=+$', re.M)
RE_QUOTES = re.compile(r"'{2,5}")
RE_WS = re.compile(r'\s+')

def strip_nested_braces(s: str) -> str:
    out, depth, i, n = [], 0, 0, len(s)
    while i < n:
        if i + 1 < n and s[i] == '{' and s[i + 1] == '{':
            depth += 1; i += 2
        elif i + 1 < n and s[i] == '}' and s[i + 1] == '}':
            if depth > 0: depth -= 1
            i += 2
        else:
            if depth == 0: out.append(s[i])
            i += 1
    return ''.join(out)

def clean_wikitext(raw: str) -> str:
    s = RE_COMMENT.sub(' ', raw)
    s = RE_REF.sub(' ', s)
    s = RE_TABLE.sub(' ', s)
    s = strip_nested_braces(s)
    s = RE_FILE.sub(' ', s)
    s = RE_LINK_PIPE.sub(r'\1', s)
    s = RE_LINK_PLAIN.sub(r'\1', s)
    s = RE_EXT_LINK.sub(r'\1', s)
    s = RE_URL.sub(' ', s)
    s = RE_TAGS.sub(' ', s)
    s = RE_HEADING.sub(r'\1.', s)
    s = RE_QUOTES.sub('', s)
    lines = [ln.lstrip('*#:; ').strip() for ln in s.splitlines() if ln.lstrip('*#:; ').strip()]
    return RE_WS.sub(' ', ' '.join(lines)).strip()

def find_dump_url():
    base = f"https://dumps.wikimedia.org/{wiki}/latest/"
    req = urllib.request.Request(base, headers={"User-Agent": ua})
    with urllib.request.urlopen(req, timeout=30) as resp:
        html = resp.read().decode("utf-8", errors="replace")
    links = re.findall(r'href="([^"]+-latest-pages-articles1\.xml[^"]*\.bz2)"', html)
    if not links:
        links = re.findall(r'href="([^"]+-latest-pages-articles\.xml\.bz2)"', html)
    if not links:
        raise RuntimeError(f"no pages-articles1 bz2 link found at {base}")
    name = sorted(links)[0]
    return name if name.startswith("http") else f"{base}{name}"

class Bz2StreamReader(io.RawIOBase):
    def __init__(self, resp):
        self.resp = resp
        self.decomp = bz2.BZ2Decompressor()
        self.buf = b""
        self.eof = False

    def readable(self):
        return True

    def readinto(self, b):
        while not self.buf and not self.eof:
            chunk = self.resp.read(65536)
            if not chunk:
                self.eof = True
                break
            try:
                self.buf += self.decomp.decompress(chunk)
            except EOFError:
                self.eof = True
                break
        n = min(len(b), len(self.buf))
        b[:n] = self.buf[:n]
        self.buf = self.buf[n:]
        return n

count = 0
dump_err = None
try:
    url = find_dump_url()
    print(f"  streaming {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": ua})
    with urllib.request.urlopen(req, timeout=60) as resp, open(out_path, "w", encoding="utf-8") as out:
        reader = io.BufferedReader(Bz2StreamReader(resp), buffer_size=131072)
        for _event, elem in ET.iterparse(reader, events=("end",)):
            if elem.tag.rsplit("}", 1)[-1] != "page":
                continue
            ns, title, is_redirect, raw_text = "", "", False, ""
            for child in elem:
                ctag = child.tag.rsplit("}", 1)[-1]
                if ctag == "ns":
                    ns = (child.text or "").strip()
                elif ctag == "title":
                    title = (child.text or "").strip()
                elif ctag == "redirect":
                    is_redirect = True
                elif ctag == "revision":
                    for rc in child:
                        if rc.tag.rsplit("}", 1)[-1] == "text":
                            raw_text = rc.text or ""
                            break
            elem.clear()
            if ns != "0" or is_redirect or not raw_text:
                continue
            low_start = raw_text.lstrip().lower()
            if low_start.startswith(("#redirect", "#redirección", "#weiterleitung")):
                continue
            cleaned = clean_wikitext(raw_text)
            if len(cleaned) < 120:
                continue
            if len(cleaned) > 2000:
                cleaned = cleaned[:2000].rsplit(" ", 1)[0]
            out.write(json.dumps({"title": title, "text": cleaned}, ensure_ascii=False) + "\n")
            count += 1
            if count % 500 == 0:
                print(f"  streamed {count}/{max_n} articles...", flush=True)
            if count >= max_n:
                break
except Exception as e:
    dump_err = e
    print(f"  [warn] dump stream stopped at {count} articles ({e}); trying MediaWiki API fallback if needed", flush=True)

if count < min(200, max_n):
    lang_code = wiki.replace("wiki", "")
    seen = set()
    mode = "a" if count > 0 else "w"
    with open(out_path, mode, encoding="utf-8") as out:
        while count < max_n:
            api_url = (
                f"https://{lang_code}.wikipedia.org/w/api.php?action=query&format=json"
                f"&generator=random&grnnamespace=0&grnlimit=20&prop=extracts&explaintext=1&exlimit=20"
            )
            req = urllib.request.Request(api_url, headers={"User-Agent": ua})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            pages = data.get("query", {}).get("pages", {})
            if not pages:
                break
            for p in pages.values():
                title = (p.get("title") or "").strip()
                text = RE_WS.sub(" ", (p.get("extract") or "")).strip()
                if not title or title in seen or len(text) < 120:
                    continue
                seen.add(title)
                if len(text) > 2000:
                    text = text[:2000].rsplit(" ", 1)[0]
                out.write(json.dumps({"title": title, "text": text}, ensure_ascii=False) + "\n")
                count += 1
                if count >= max_n:
                    break
            if count % 200 == 0:
                print(f"  api fetched {count}/{max_n} articles...", flush=True)

if count == 0:
    raise SystemExit(f"failed to fetch any articles for {wiki}: {dump_err}")
print(f"  done: {count} articles", flush=True)
PYEOF
        mv -f "${tmp_out}" "${out_jsonl}"
        echo "[ok] ${label}: $(wc -l < "${out_jsonl}") articles -> ${out_jsonl}"
    }

    stream_l3_wiki "eswiki" "${TEXT_DIR}/eswiki_es.jsonl" "${ESWIKI_MAX_ARTICLES}" "Spanish Wikipedia (L3)"
    stream_l3_wiki "dewiki" "${TEXT_DIR}/dewiki_de.jsonl" "${DEWIKI_MAX_ARTICLES}" "German Wikipedia (L3)"
fi

# 8. Write MANIFEST.json
uv run python - "${DATASETS_DIR}" "${MANIFEST_FILE}" <<'PYEOF'
import json
import os
import sys
from datetime import datetime, timezone

datasets_dir, manifest_path = sys.argv[1], sys.argv[2]

def count_lines(p):
    if not os.path.isfile(p):
        return 0
    with open(p, 'rb') as f:
        return sum(1 for _ in f)

def count_files(d, ext):
    if not os.path.isdir(d):
        return 0
    return sum(1 for n in os.listdir(d) if n.endswith(ext))

coco_captions = 0
cap_path = os.path.join(datasets_dir, "coco2017/annotations/captions_val2017.json")
if os.path.isfile(cap_path):
    with open(cap_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        coco_captions = len(data.get("annotations", []))

manifest = {
    "generated_at": datetime.now(timezone.utc).isoformat(),
    "datasets_dir": datasets_dir,
    "esc50": {
        "wav_dir": os.path.join(datasets_dir, "esc50/audio"),
        "meta_csv": os.path.join(datasets_dir, "esc50/meta/esc50.csv"),
        "wav_count": count_files(os.path.join(datasets_dir, "esc50/audio"), ".wav"),
    },
    "coco2017_val": {
        "images_dir": os.path.join(datasets_dir, "coco2017/val2017"),
        "captions_json": cap_path,
        "instances_json": os.path.join(datasets_dir, "coco2017/annotations/instances_val2017.json"),
        "image_count": count_files(os.path.join(datasets_dir, "coco2017/val2017"), ".jpg"),
        "caption_count": coco_captions,
    },
    "text": {
        "tinystories_valid": {
            "path": os.path.join(datasets_dir, "text/tinystories_valid.txt"),
            "bytes": os.path.getsize(os.path.join(datasets_dir, "text/tinystories_valid.txt")) if os.path.isfile(os.path.join(datasets_dir, "text/tinystories_valid.txt")) else 0,
            "lines": count_lines(os.path.join(datasets_dir, "text/tinystories_valid.txt")),
        },
        "simplewiki_en": {
            "path": os.path.join(datasets_dir, "text/simplewiki_en.jsonl"),
            "bytes": os.path.getsize(os.path.join(datasets_dir, "text/simplewiki_en.jsonl")) if os.path.isfile(os.path.join(datasets_dir, "text/simplewiki_en.jsonl")) else 0,
            "articles": count_lines(os.path.join(datasets_dir, "text/simplewiki_en.jsonl")),
        },
        "ptwiki_pt": {
            "path": os.path.join(datasets_dir, "text/ptwiki_pt.jsonl"),
            "bytes": os.path.getsize(os.path.join(datasets_dir, "text/ptwiki_pt.jsonl")) if os.path.isfile(os.path.join(datasets_dir, "text/ptwiki_pt.jsonl")) else 0,
            "articles": count_lines(os.path.join(datasets_dir, "text/ptwiki_pt.jsonl")),
        },
    },
    "openwordnet_pt": {
        "path": os.path.join(datasets_dir, "wordnet_pt/wn-data-por.tab"),
        "lines": count_lines(os.path.join(datasets_dir, "wordnet_pt/wn-data-por.tab")),
    },
}

tmp = manifest_path + ".part"
with open(tmp, 'w', encoding='utf-8') as f:
    json.dump(manifest, f, indent=2)
os.replace(tmp, manifest_path)
print("[ok] Wrote MANIFEST.json")
PYEOF

echo "[$(date -Is)] All M17-M19 datasets downloaded and unpacked successfully."
