# RAG Q/A POC with OpenAI Embeddings + ChromaDB + Critic Agent
# ---------------------------------------------------------------------------
# Requirements:
# pip install chromadb openai nltk python-dotenv

import os
import hashlib
from dotenv import load_dotenv
import chromadb
from openai import OpenAI

import json
import csv
import time

import nltk

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
from nltk.tokenize import sent_tokenize

# -----------------------------
# Config
# -----------------------------
DATA_PATH = "data.txt"
JSON_PATH = "questions.json"
DB_DIR = "./chroma_db"
HASH_FILE = os.path.join(DB_DIR, "data.hash")
COLLECTION_NAME = "rag_collection"

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# -----------------------------
# Utils
# -----------------------------
def load_txt(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


# Luo tiedostolle hash md5
def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


# Luo kansio ja tallentaa hashin
def save_hash(h):
    os.makedirs(DB_DIR, exist_ok=True)
    with open(HASH_FILE, "w") as f:
        f.write(h)


# Lataa hash jos on olemassa
def load_hash():
    if not os.path.exists(HASH_FILE):
        return None
    with open(HASH_FILE, "r") as f:
        return f.read().strip()


# Luo id
def chunk_id(text):
    return hashlib.md5(text.encode()).hexdigest()


# -----------------------------
# Sentence-based chunking
# -----------------------------
def chunk_text(text, max_chunk_size=800, overlap=2):
    # Jaa teksti lauseisiin ja palauta lista, joka sisältää lauseet.
    sentences = sent_tokenize(text)
    chunks, current = [], []
    length = 0

    # Käsittele lause kerrallaan ja lisää lauseet chunks -listaan niin kauan kunnes max pituus on saavutettu.
    for s in sentences:
        if length + len(s) <= max_chunk_size:
            current.append(s)
            length += len(s)
        # Jos maksimi pituus on saavutettu niin lisää lause chunks -listaan uutena elementtinä.
        else:
            chunks.append(" ".join(current))
            current = current[-overlap:] if overlap > 0 else []
            current.append(s)
            length = sum(len(x) for x in current)

    # Lisää viimeinen lause chunk -listaan.
    if current:
        chunks.append(" ".join(current))

    return chunks


# -----------------------------
# OpenAI Embeddings
# -----------------------------
def embed_texts(texts):
    response = client.embeddings.create(model="text-embedding-3-small", input=texts)
    return [d.embedding for d in response.data], response.usage.total_tokens


# -----------------------------
# Chroma (persistent)
# -----------------------------
chroma_client = chromadb.PersistentClient(path=DB_DIR)
collection = chroma_client.get_or_create_collection(
    name="rag_collection", configuration={"hnsw": {"space": "cosine"}}
)


# -----------------------------
# Ingest data if needed
# -----------------------------
def ingest_if_needed(path):

    # Tarkista, että tiedosto on olemassa sijainnissa, jos ei palauta virhe.
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}")

    # Luo tiedostolle hajautusarvo, lataa olemassa oleva hajautusarvo
    current_hash = file_hash(path)
    stored_hash = load_hash()

    # Ohita upottaminen, jos tiedosto on tallennettu tietokantaan eli, jos hajautusarvot ovat samat ja tietokannassa on tiedosto.
    if stored_hash == current_hash and collection.count() > 0:
        print(f"[Ingest] Skipped (no changes detected)")
        return

    # Aloita upottaminen:
    # 1. Lataa tiedosto ja pilko tiedoston teksti paloihin.
    print("Running ingestion...")
    text = load_txt(path)
    chunks = chunk_text(text)
    # 2. Luo upotukset tekemällä api kutsu. Luo tunnukset (ids).
    embeddings, _ = embed_texts(chunks)
    ids = [chunk_id(chunk) for chunk in chunks]

    # Jos tietokannassa on tiedosto, mutta hajautusarvo on muuttunut (tiedostoa on muokattu), tyhjennä edellinen tiedosto tietokannasta.
    if collection.count() > 0:
        collection.delete(where={})  # clear all
        print(f"Clearing the collection...")
    # Lisää upotettu tieto tietokantaan: chunksit , upotukset, id ja (metadata haluttaessa)
    collection.add(documents=chunks, embeddings=embeddings, ids=ids)
    # Tallenna hajautusarvo tiedostoon.
    save_hash(current_hash)
    print(f"[Ingest] Done. {len(chunks)} chunks stored.")


# -----------------------------
# Retrieval
# -----------------------------
# Funktio, joka hakee tiedon tietokannasta hyödyntäen semanttista hakua.
def retrieve(query, k=3):
    # Kysymyksien upottaminen, jotta niille saadaan vektoriarvot
    embeddings, tokens = embed_texts([query])
    q_emb = embeddings[0]
    # Hae kysymys tietokannasta hakien kosinin lähin naapuri
    res = collection.query(query_embeddings=[q_emb], n_results=k)
    return res["documents"][0], tokens


# -----------------------------
# Generation (LLM)
# -----------------------------
def generate_answer(query, context):
    response = client.responses.create(
        model="gpt-4o-mini",
        temperature=0.2,
        input=[
            {
                "role": "system",
                "content": "Answer the question as well as you can using the context. If not found, say I don't know.",
            },
            {
                "role": "user",
                "content": f"""
Context:
{context}
Question:
{query}
""",
            },
        ],
    )
    # Palauta LLM:n vastaus
    print(f"Response from LLM: {response}")
    return response.output[0].content[0].text, response.usage.total_tokens


# -----------------------------
# Evaluator Agent
# -----------------------------
def evaluate_answer(query, answer, context):
    response = client.responses.create(
        model="gpt-4.1-mini",
        temperature=0,
        input=[
            {
                "role": "system",
                "content": "Extract atomic factual claims from the answer and classify each claim as SUPPORTED or UNSUPPORTED using ONLY the context."
                "If the answer or sentence contains multiple facts, split it into multiple claims."
                "It is valid to return an empty list of claims ONLY if the answer is either I don't know or Not enough information.",
            },
            {
                "role": "user",
                "content": f"""
You must return a valid JSON:
{{
  "claims": [
    {{
      "claim": "...",
      "status": "SUPPORTED or UNSUPPORTED"
    }}
  ]
}}
Context:
{context}
Question:
{query}
Answer:
{answer}
""",
            },
        ],
    )

    text = response.output[0].content[0].text
    try:
        return json.loads(text), response.usage.total_tokens
    except json.JSONDecodeError:
        print("Failed to parse JSON")
        return {"claims": []}, response.usage.total_tokens


# -----------------------------
# Metrics
# -----------------------------
def compute_metrics(claims):

    if not claims:
        return None

    supported = sum(1 for c in claims if c["status"] == "SUPPORTED")
    unsupported = sum(1 for c in claims if c["status"] == "UNSUPPORTED")
    total = supported + unsupported
    if total == 0:
        return None

    groundedness = supported / total
    return groundedness


# -----------------------------
# Abstention
# -----------------------------
def check_abstention(answer, label):
    answer = answer.lower()

    return (
        any(
            p in answer
            for p in ["i don't know", "i do not know", "not enough information"]
        )
        and label == "NOT_FOUND"
    )


# -----------------------------
# Classification
# -----------------------------
def classify(
    groundedness,
    coverage,
    abstained,
):
    if abstained:
        return "ABSTAINED"

    if coverage == 0 or groundedness is None:
        return "UNSUPPORTED"

    if groundedness >= 0.99:
        return "SUPPORTED"

    return "UNSUPPORTED"


# -----------------------------
# RAG
# -----------------------------
# Baseline funktio kutsuu llm ilman evaluointia.
def rag_baseline(query):
    # Hae kysymyksen konteksti tietokannasta.
    t1 = time.time()
    docs, tokens_ret = retrieve(query)
    context = "\n".join(docs)

    t2 = time.time()
    # Generoi vastaukset kutsumalla openAI funktiota.
    answer, tokens_gen = generate_answer(query, context)

    t3 = time.time()

    return {
        "answer": answer,
        "latency_total": round((t3 - t1) * 1000, 2),
        "latency_retrieval": round((t2 - t1) * 1000, 2),
        "latency_generation": round((t3 - t2) * 1000, 2),
        "tokens_generation": tokens_gen,
        "tokens_retrieval": tokens_ret,
    }


# -----------------------------
# RAG + Evaluator
# -----------------------------
def rag_with_evaluator(query):
    # Hae kysymyksen konteksti tietokannasta
    t1 = time.time()
    docs, tokens_ret = retrieve(query)

    # Luo konteksi haetuista dokumenteista
    context = "\n".join(docs)
    t2 = time.time()

    # Generoi vastaukset kutsumalla llm api
    answer, tokens_gen = generate_answer(query, context)
    t3 = time.time()
    evaluation, tokens_eval = evaluate_answer(query, answer, context)

    t4 = time.time()

    return {
        "answer": answer,
        "claims": evaluation.get("claims", []),
        "latency_total": round((t4 - t1) * 1000, 2),
        "latency_retrieval": round((t2 - t1) * 1000, 2),
        "latency_generation": round((t3 - t2) * 1000, 2),
        "latency_evaluation": round((t4 - t3) * 1000, 2),
        "tokens_generation": tokens_gen,
        "tokens_evaluation": tokens_eval,
        "tokens_retrieval": tokens_ret,
    }


# -----------------------------
# Run RAG
# -----------------------------
def run_baseline(json_path, output_csv="baseline_results.csv"):

    with open(json_path, "r", encoding="utf-8") as f:
        questions = json.load(f)

    results = []
    for q in questions:
        question = q["question"]
        label = q["label"]
        result = rag_baseline(question)

        results.append(
            {
                "question": question,
                "label": label,
                "answer": result["answer"],
                "latency_total": result["latency_total"],
                "latency_retrieval": result["latency_retrieval"],
                "latency_generation": result["latency_generation"],
                "tokens_generation": result["tokens_generation"],
                "tokens_retrieval": result["tokens_retrieval"],
            }
        )
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "question",
                "label",
                "answer",
                "latency_total",
                "latency_retrieval",
                "latency_generation",
                "tokens_generation",
                "tokens_retrieval",
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSaved results to {output_csv}")


# -----------------------------
# Run experiment: RAG + eval
# -----------------------------
def run_experiment(json_path, output_csv="results.csv"):

    with open(json_path, "r", encoding="utf-8") as f:
        questions = json.load(f)

    results = []

    for q in questions:
        question = q["question"]
        label = q["label"]

        result = rag_with_evaluator(question)
        claims = result["claims"]
        groundedness = compute_metrics(claims)

        results.append(
            {
                "question": question,
                "label": label,
                "answer": result["answer"],
                "groundedness": groundedness,
                "latency_total": result["latency_total"],
                "latency_retrieval": result["latency_retrieval"],
                "latency_generation": result["latency_generation"],
                "latency_evaluation": result["latency_evaluation"],
                "tokens_generation": result["tokens_generation"],
                "tokens_evaluation": result["tokens_evaluation"],
                "tokens_retrieval": result["tokens_retrieval"],
                "claims": claims,
            }
        )

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "question",
                "label",
                "answer",
                "groundedness",
                "latency_total",
                "latency_retrieval",
                "latency_generation",
                "latency_evaluation",
                "tokens_generation",
                "tokens_evaluation",
                "tokens_retrieval",
                "claims",
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSaved results to {output_csv}")


# Apufunktio tietokannan tyhjentämiseen
def clean_database():
    chroma_client.delete_collection("rag_collection")


# -----------------------------
# Ohjelman ajo
# -----------------------------
if __name__ == "__main__":

    # clean_database()

    # Indexing pipeline
    ingest_if_needed(DATA_PATH)

    try:
        # Baseline pipeline
        run_baseline(JSON_PATH)
    except:
        print("Error running baseline RAG.")

    try:
        # Evaluation pipeline
        run_experiment(JSON_PATH)
    except:
        print("Error running RAG + eval.")
