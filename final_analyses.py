import pandas as pd
import matplotlib.pyplot as plt
import ast

# -----------------------------
# Asetukset
# -----------------------------
RESULT_FILE = "results.csv"
BASELINE_FILE = "baseline_results.csv"
OUTPUT_FILE = "analyysit.txt"

# -----------------------------
# Datan lataus
# -----------------------------
df_eval = pd.read_csv(RESULT_FILE)
df_base = pd.read_csv(BASELINE_FILE)

# -----------------------------
# Suomennokset
# -----------------------------
label_map = {
    "SUPPORTED": "Tuettu",
    "UNSUPPORTED": "Ei tuettu",
}
df_eval["label"] = df_eval["label"].replace(label_map)

# -----------------------------
# AI-evaluaation tokenit
# -----------------------------
df_eval["tokens_total"] = (
    df_eval["tokens_generation"]
    + df_eval["tokens_evaluation"]
    + df_eval["tokens_retrieval"]
)
df_base["tokens_total"] = df_base["tokens_generation"] + df_base["tokens_retrieval"]


# -----------------------------
# Groundedness / Perusteltavuus
# -----------------------------
groundedness_mean = df_eval["groundedness"].mean()
plt.figure(figsize=(6, 4))
df_eval["groundedness"].dropna().hist()
plt.title("Perusteltavuuden jakauma")
plt.xlabel("Groundedness")
plt.ylabel("Lukumäärä")
plt.tight_layout()
plt.show()

# -----------------------------
# Latenssit
# -----------------------------
eval_latency_total = df_eval["latency_total"].mean()
eval_latency_generation = df_eval["latency_generation"].mean()
eval_latency_retrieval = df_eval["latency_retrieval"].mean()
eval_latency_evaluation = df_eval["latency_evaluation"].mean()

base_latency_total = df_base["latency_total"].mean()
base_latency_generation = df_base["latency_generation"].mean()
base_latency_retrieval = df_base["latency_retrieval"].mean()

# Latenssijakauma
plt.figure(figsize=(6, 4))
df_eval["latency_total"].hist()

plt.title("Kokonaislatenssin jakauma evaluoinnissa")
plt.xlabel("Latenssi (ms)")
plt.ylabel("Lukumäärä")

plt.tight_layout()
plt.show()

# -----------------------------
# Tokenit
# -----------------------------
eval_tokens_mean = df_eval["tokens_total"].mean()
eval_tokens_total = df_eval["tokens_total"].sum()
base_tokens_mean = df_base["tokens_total"].mean()

# Tokenit vs latenssi AI-evaluoinnissa
plt.figure(figsize=(6, 4))
plt.scatter(df_eval["tokens_total"], df_eval["latency_total"])
plt.xlabel("Tokenien määrä")
plt.ylabel("Latenssi (ms)")
plt.title("Tokenien ja latenssin suhde evaluoinnissa")
plt.tight_layout()
plt.show()


# -----------------------------
# Evaluaation tokenit prosessien mukaan eroteltuina
# -----------------------------
# Keskimääräiset tokenit per kysymys statuksen mukaan
grouped_mean = df_eval.groupby("label")[
    ["tokens_retrieval", "tokens_generation", "tokens_evaluation"]
].mean()

plt.figure(figsize=(8, 6))

plt.bar(grouped_mean.index, grouped_mean["tokens_retrieval"], label="Retrieval")

plt.bar(
    grouped_mean.index,
    grouped_mean["tokens_generation"],
    bottom=grouped_mean["tokens_retrieval"],
    label="Generation",
)

plt.bar(
    grouped_mean.index,
    grouped_mean["tokens_evaluation"],
    bottom=(grouped_mean["tokens_retrieval"] + grouped_mean["tokens_generation"]),
    label="Evaluation",
)

plt.ylabel("Tokenien kulutuksen keskiarvo")
plt.xlabel("Status")
plt.title("Tokenien kulutuksien keskiarvot jaoteltuna")
plt.legend()

plt.tight_layout()
plt.show()

# -----------------------------
# Latenssin vertailu
# -----------------------------
comparison_df = pd.DataFrame(
    {
        "Järjestelmä": ["Baseline", "RAG + evaluointi"],
        "Latenssi": [base_latency_total, eval_latency_total],
    }
)

plt.figure(figsize=(6, 4))
plt.bar(comparison_df["Järjestelmä"], comparison_df["Latenssi"])
plt.title("Kokonaislatenssin vertailu")
plt.ylabel("Latenssi (ms)")
plt.tight_layout()
plt.show()


# -----------------------------
# Väitteiden status-analyysi
# -----------------------------
def count_claim_statuses(cell):
    try:
        claims = ast.literal_eval(cell)
        supported = sum(1 for c in claims if c.get("status") == "SUPPORTED")
        unsupported = sum(1 for c in claims if c.get("status") == "UNSUPPORTED")
        return pd.Series([supported, unsupported])
    except:
        return pd.Series([0, 0])


df_eval[["SUPPORTED", "UNSUPPORTED"]] = df_eval["claims"].apply(count_claim_statuses)
supported_total = df_eval["SUPPORTED"].sum()
unsupported_total = df_eval["UNSUPPORTED"].sum()
claims_total = supported_total + unsupported_total
supported_pct = supported_total / claims_total * 100
unsupported_pct = unsupported_total / claims_total * 100

# Piirakkakaavio
plt.figure(figsize=(6, 6))
plt.pie(
    [supported_total, unsupported_total],
    labels=["Tuettu", "Ei tuettu"],
    autopct="%1.1f%%",
)

plt.title("Väitteiden jakauma")
plt.show()


# -----------------------------
# Yhteenveto tiedostoon
# -----------------------------
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    f.write("=== EVALUAATION YHTEENVETO ===\n\n")
    f.write(f"Keskimääräinen groundedness: " f"{groundedness_mean * 100:.2f}%\n")
    f.write(f"Tuetut väitteet: " f"{supported_pct:.2f}%\n")
    f.write(f"Ei tuetut väitteet: " f"{unsupported_pct:.2f}%\n\n")
    f.write("\n")
    f.write("\n")
    f.write(f"Keskimääräinen kokonaislatenssi: " f"{eval_latency_total:.2f} ms\n")
    f.write(f"Keskimääräinen retrieval-latenssi: " f"{eval_latency_retrieval:.2f} ms\n")
    f.write(
        f"Keskimääräinen generointilatenssi: " f"{eval_latency_generation:.2f} ms\n"
    )
    f.write(
        f"Keskimääräinen evaluointilatenssi: " f"{eval_latency_evaluation:.2f} ms\n\n"
    )
    f.write(f"Keskimääräinen tokenkulutus: " f"{eval_tokens_mean:.2f}\n")
    f.write(f"Tokenkulutus yhteensä: " f"{eval_tokens_total:.0f}\n\n")
    f.write("=== BASELINE ===\n\n")
    f.write(f"Keskimääräinen kokonaislatenssi: " f"{base_latency_total:.2f} ms\n")
    f.write(f"Keskimääräinen retrieval-latenssi: " f"{base_latency_retrieval:.2f} ms\n")
    f.write(
        f"Keskimääräinen generointilatenssi: " f"{base_latency_generation:.2f} ms\n"
    )
    f.write(f"Keskimääräinen tokenkulutus: " f"{base_tokens_mean:.2f}\n")
print("Analyysi valmis.")
