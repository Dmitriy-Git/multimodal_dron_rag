import os
import io
import re
import time
import base64
import textwrap
from itertools import groupby

import numpy as np
import pandas as pd
import requests
import deeplake
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image, ImageDraw
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine_similarity
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Document, Settings
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI as LlamaOpenAI

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")
ACTIVELOOP_TOKEN = os.getenv("ACTIVELOOP_TOKEN")
DATA_DIR = os.getenv("DATA_DIR", "./data")
VISDRONE_PATH = "hub://activeloop/visdrone-det-train"
BOXED_IMAGE_PATH = "./boxed_image.jpg"

Settings.embed_model = OpenAIEmbedding(api_key=OPENAI_API_KEY, api_base=OPENAI_BASE_URL)
Settings.llm = LlamaOpenAI(api_key=OPENAI_API_KEY, api_base=OPENAI_BASE_URL)

similarity_model = SentenceTransformer("all-MiniLM-L6-v2")
openai_client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)

URLS = [
    "https://github.com/VisDrone/VisDrone-Dataset",
    "https://paperswithcode.com/dataset/visdrone",
    "https://openaccess.thecvf.com/content_ECCVW_2018/papers/11133/Zhu_VisDrone-DET2018_The_Vision_Meets_Drone_Object_Detection_in_Image_Challenge_ECCVW_2018_paper.pdf",
    "https://github.com/VisDrone/VisDrone2018-MOT-toolkit",
    "https://en.wikipedia.org/wiki/Object_detection",
    "https://en.wikipedia.org/wiki/Computer_vision",
    "https://en.wikipedia.org/wiki/Convolutional_neural_network",
    "https://en.wikipedia.org/wiki/Unmanned_aerial_vehicle",
    "https://www.faa.gov/uas/",
    "https://www.tensorflow.org/",
    "https://pytorch.org/",
    "https://keras.io/",
    "https://arxiv.org/abs/1804.06985",
    "https://arxiv.org/abs/2202.11983",
    "https://motchallenge.net/",
    "http://www.cvlibs.net/datasets/kitti/",
    "https://www.dronedeploy.com/",
    "https://www.dji.com/",
    "https://arxiv.org/",
    "https://openaccess.thecvf.com/",
    "https://roboflow.com/",
    "https://www.kaggle.com/",
    "https://paperswithcode.com/",
    "https://github.com/",
]


# --- Pipeline 1: Scrape & save text data ---

def clean_text(content: str) -> str:
    content = re.sub(r"\[\d+\]", "", content)
    content = re.sub(r"[^\w\s\.]", "", content)
    return content


def fetch_and_clean(url: str) -> str | None:
    headers = {"User-Agent": "Mozilla/5.0 (compatible; DroneRAGBot/1.0)"}
    try:
        response = requests.get(url, timeout=15, headers=headers)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, "html.parser")

        content = soup.find("div", {"class": "mw-parser-output"}) or soup.find("div", {"id": "content"})
        if content is None:
            return None

        for section_title in ["References", "Bibliography", "External links", "See also", "Notes"]:
            section = content.find("span", id=section_title)
            while section:
                for sib in section.parent.find_next_siblings():
                    sib.decompose()
                section.parent.decompose()
                section = content.find("span", id=section_title)

        text = content.get_text(separator=" ", strip=True)
        return clean_text(text)
    except requests.exceptions.RequestException as e:
        print(f"  Skipping {url}: {e}")
        return None


def scrape_documents(urls: list[str], output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    print(f"Scraping {len(urls)} URLs into '{output_dir}'...")
    for url in urls:
        stripped = url.rstrip("/")
        article_name = stripped.split("/")[-1].replace(".html", "") or stripped.split("/")[-2]
        filename = os.path.join(output_dir, f"{article_name}.txt")
        text = fetch_and_clean(url)
        if text:
            with open(filename, "w", encoding="utf-8") as f:
                f.write(text)
            print(f"  Saved: {filename}")
    print("Scraping done.\n")


# --- Pipeline 2: Build in-memory vector index ---

def build_llm_query_engine(data_dir: str, similarity_top_k: int = 3, temperature: float = 0.1):
    documents = SimpleDirectoryReader(data_dir).load_data()
    print(f"Loaded {len(documents)} document chunks from '{data_dir}'")

    index = VectorStoreIndex.from_documents(documents)
    return index.as_query_engine(similarity_top_k=similarity_top_k, temperature=temperature, num_output=1024)


# --- Pipeline 3: Query ---

def query_llm(engine, user_input: str) -> str:
    start_time = time.time()
    response = engine.query(user_input)
    elapsed = time.time() - start_time
    print(f"LLM query execution time: {elapsed:.4f} seconds")
    return str(response)


# --- Multimodal RAG: VisDrone dataset ---

def load_visdrone_dataset(dataset_path: str, token: str):
    return deeplake.load(dataset_path, token=token, read_only=True)


def build_visdrone_dataframe(ds) -> pd.DataFrame:
    rows = []
    for i, sample in enumerate(ds):
        rows.append({
            "image": sample.images.tobytes(),
            "boxes": [box.tolist() for box in sample.boxes.numpy(aslist=True)],
            "labels": sample.labels.data()["text"],
        })
    df = pd.DataFrame(rows)
    df["doc_id"] = df.index.astype(str)
    return df


def build_multimodal_query_engine(df: pd.DataFrame, similarity_top_k: int = 1, temperature: float = 0.1):
    documents = [
        Document(text=" ".join(row["labels"]), doc_id=row["doc_id"])
        for _, row in df.iterrows()
    ]
    index = VectorStoreIndex.from_documents(documents)
    return index.as_query_engine(similarity_top_k=similarity_top_k, temperature=temperature, num_output=1024)


def get_unique_words(text: str) -> list[str]:
    words = text.lower().strip().split()
    return [word for word, _ in groupby(sorted(words))]


def display_image_with_bboxes(ds, image_data: bytes, bboxes, labels, label_name: str, ind: int = 0):
    img = Image.open(io.BytesIO(image_data))
    class_names = ds.labels[ind].info["class_names"]

    relevant_indices = []
    if class_names:
        try:
            label_index = class_names.index(label_name)
            relevant_indices = np.where(labels == label_index)[0]
        except ValueError:
            print(f"Warning: Label '{label_name}' not found. Displaying all boxes.")
            relevant_indices = range(len(labels))

    draw = ImageDraw.Draw(img)
    for idx, box in enumerate(bboxes):
        if idx in relevant_indices:
            x1, y1, w, h = box
            draw.rectangle([x1, y1, x1 + w, y1 + h], outline="red", width=2)
            draw.text((x1, y1), label_name, fill="red")

    img.save(BOXED_IMAGE_PATH)
    print(f"Saved annotated image to {BOXED_IMAGE_PATH}")
    return img


def process_and_display(response, df: pd.DataFrame, ds, unique_words: list[str]):
    for i, sample in enumerate(ds):
        for node in response.source_nodes:
            related_node_info = next(iter(node.node.relationships.values()))
            original_doc_id = related_node_info.node_id

            try:
                row_index = df[df["doc_id"] == original_doc_id].index[0]
            except IndexError:
                continue

            if i == row_index:
                labels = ds.labels[i].data()["value"]
                image_data = ds.images[i].tobytes()
                bboxes = ds.boxes[i].numpy()
                ibox = unique_words[0] if unique_words else "object"
                display_image_with_bboxes(ds, image_data, bboxes, labels, label_name=ibox, ind=i)
                return ibox
    return None


# --- Vision analysis ---

def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def analyze_image_with_vision(keyword: str, image_path: str = BOXED_IMAGE_PATH) -> str:
    base64_image = encode_image(image_path)
    response = openai_client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": f"You are a helpful assistant that analyzes images that contain {keyword}."},
            {"role": "user", "content": [
                {"type": "text", "text": f"Analyze the following image, tell me if there is one {keyword} or more in the bounding boxes and analyse them:"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_image}"}},
            ]},
        ],
        temperature=0.0,
    )
    return response.choices[0].message.content


# --- Performance metrics ---

def cosine_similarity_embeddings(text1: str, text2: str) -> float:
    emb1 = similarity_model.encode(text1)
    emb2 = similarity_model.encode(text2)
    return float(sklearn_cosine_similarity([emb1], [emb2])[0][0])


# === Main ===

if __name__ == "__main__":
    if not os.listdir(DATA_DIR) if os.path.isdir(DATA_DIR) else True:
        scrape_documents(URLS, DATA_DIR)
    else:
        print(f"Data directory '{DATA_DIR}' already has files, skipping scrape.\n")

    user_input = "How do drones identify a bicycle?"

    # --- Text RAG ---
    print("=" * 60)
    print("TEXT RAG")
    print("=" * 60)
    llm_engine = build_llm_query_engine(DATA_DIR)
    llm_response = query_llm(llm_engine, user_input)
    print(textwrap.fill(llm_response, 100))

    # --- Multimodal RAG ---
    print("\n" + "=" * 60)
    print("MULTIMODAL RAG")
    print("=" * 60)
    ds = load_visdrone_dataset(VISDRONE_PATH, ACTIVELOOP_TOKEN)
    df_vis = build_visdrone_dataframe(ds)
    print(f"VisDrone dataset: {len(df_vis)} images loaded")

    mm_engine = build_multimodal_query_engine(df_vis)
    start_time = time.time()
    mm_response = mm_engine.query(user_input)
    print(f"Multimodal query time: {time.time() - start_time:.4f} seconds")
    print(textwrap.fill(str(mm_response), 100))

    for node in mm_response.source_nodes:
        unique_words = get_unique_words(node.get_text())
        print(f"Unique words: {unique_words}")

    keyword = process_and_display(mm_response, df_vis, ds, unique_words)

    # --- Vision analysis ---
    vision_response = None
    if keyword and os.path.exists(BOXED_IMAGE_PATH):
        print("\n" + "=" * 60)
        print("VISION ANALYSIS")
        print("=" * 60)
        try:
            vision_response = analyze_image_with_vision(keyword)
            print(textwrap.fill(vision_response, 100))
        except Exception as e:
            print(f"Vision analysis unavailable: {e}")

    # --- Performance metrics ---
    print("\n" + "=" * 60)
    print("PERFORMANCE METRICS")
    print("=" * 60)
    llm_score = cosine_similarity_embeddings(user_input, llm_response)
    print(f"LLM similarity score:        {llm_score:.3f}")

    if vision_response:
        mm_query = user_input + keyword + "s"
        mm_score = cosine_similarity_embeddings(mm_query, vision_response)
        print(f"Multimodal similarity score: {mm_score:.3f}")

        combined = (llm_score + mm_score) / 2
        print(f"Combined RAG score:          {combined:.3f}")
