"""
Reproduce the DeepRare *disease diagnosis* experiment (not gene ranking) on the
mygene2 dataset using GPT-4.

It uses:
  - the exact diagnosis prompt from DeepRare/data.py (RarePrompt.diagnosis_prompt)
  - the OpenAI handler logic from DeepRare/api/interface.py (Openai_api.get_completion)
  - phenotype id -> name mapping from DeepRare/database/phenotype_mapping.json

Input cases: ../../mygene2_5.7.22.txt (JSON lines). Gold label = "disease_name".

The OpenAI key is read from the OPENAI_API_KEY environment variable (no Azure).
Results are written one JSON file per patient so the run is resumable.
"""
import os
import re
import json
import time

from openai import OpenAI

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DATA_FILE = os.path.abspath(os.path.join(REPO, "..", "mygene2_5.7.22.txt"))
PHENO_MAP = os.path.join(REPO, "database", "phenotype_mapping.json")

MODEL = os.environ.get("OPENAI_MODEL", "gpt-4")
# Keep each model's outputs in their own directory so reruns with a different
# model do not collide. gpt-4 keeps the original "results/" for back-compat.
_default_results = "results" if MODEL == "gpt-4" else "results_" + re.sub(r"[^A-Za-z0-9]+", "_", MODEL)
RESULTS_DIR = os.environ.get("RESULTS_DIR", os.path.join(HERE, _default_results))

# ---- Prompt copied verbatim from DeepRare/data.py (RarePrompt) ----
SYSTEM_PROMPT = (
    "You are a specialist in the field of rare diseases."
    " You will be provided and asked about a complicated clinical case; \
                                        read it carefully and then provide a diverse and comprehensive differential diagnosis. \
                                        Also, you will be provided some knowledge about the patient's phenotype and online diagnosis suggestions as reference, please read it carefully."
)


def diagnosis_prompt(patient_info: str) -> str:
    # Identical to DeepRare/data.py RarePrompt.diagnosis_prompt, except the
    # number of diagnoses is raised from 5 to 10 so that Recall@10 is meaningful
    # (the original prompt only requests 5).
    info_type = "phenotype"
    prompt = ""
    prompt += f"Patient's {info_type}: {patient_info}\n"
    prompt += "Enumerate the top 10 most likely diagnoses. Be precise, and try to cover many unique possibilities. "
    prompt += "Each diagnosis should be a rare disease. "
    prompt += "Use ## to tag the disease name. "
    prompt += "Make sure to reorder the diagnoses from most likely to least likely. "
    prompt += "The top 10 diagnoses are:"
    return prompt


def get_completion(client, system_prompt, prompt, seed=42, retries=4):
    """Mirror of Openai_api.get_completion with simple retry.

    Reasoning models (gpt-5 and the o-series) reject some chat params that
    classic models accept (e.g. `seed`). We start with the original kwargs and
    drop any parameter the API complains about, so the same code works for
    gpt-4 and gpt-5.
    """
    kwargs = {
        "model": MODEL,
        "seed": seed,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
    }
    for attempt in range(retries):
        try:
            completion = client.chat.completions.create(**kwargs)
            return str(completion.choices[0].message.content)
        except Exception as e:
            msg = str(e)
            # If the model rejects an unsupported parameter, drop it and retry
            # immediately (does not count against the backoff retries).
            dropped = False
            for param in ("seed", "temperature", "top_p"):
                if param in kwargs and (f"'{param}'" in msg or f'"{param}"' in msg or f" {param} " in msg) and (
                    "unsupported" in msg.lower() or "not supported" in msg.lower() or "unknown" in msg.lower()
                ):
                    kwargs.pop(param, None)
                    print(f"  dropping unsupported param '{param}' and retrying")
                    dropped = True
            if dropped:
                continue
            print(f"  API error (attempt {attempt+1}/{retries}): {e}")
            time.sleep(5 * (attempt + 1))
    return None


def load_patients():
    pheno_map = json.load(open(PHENO_MAP, encoding="utf-8-sig"))
    patients = []
    with open(DATA_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            hpo_ids = rec["positive_phenotypes"]
            # same filtering as DeepRare data.py: keep only mapped HPO ids
            pheno_names = [pheno_map[h] for h in hpo_ids if h in pheno_map]
            patient_info = ", ".join(pheno_names)
            patients.append({
                "id": rec["id"],
                "disease_name": rec["disease_name"],
                "omim": rec.get("omim"),
                "orpha_id": rec.get("orpha_id"),
                "phenotype_ids": hpo_ids,
                "phenotypes": pheno_names,
                "patient_info": patient_info,
            })
    return patients


def main():
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise SystemExit(
            "OPENAI_API_KEY is not set in the environment. "
            "Export it (export OPENAI_API_KEY=sk-...) and re-run."
        )
    os.makedirs(RESULTS_DIR, exist_ok=True)
    client = OpenAI(api_key=api_key)

    patients = load_patients()
    print(f"Model: {MODEL}  |  patients: {len(patients)}")

    for i, p in enumerate(patients):
        out_file = os.path.join(RESULTS_DIR, f"patient_{i}.json")
        if os.path.exists(out_file):
            continue
        prompt = diagnosis_prompt(p["patient_info"])
        t0 = time.time()
        resp = get_completion(client, SYSTEM_PROMPT, prompt)
        if resp is None:
            print(f"[{i}] FAILED, skipping (will retry on next run)")
            continue
        rec = dict(p)
        rec["llm_response"] = resp
        rec["time_taken"] = time.time() - t0
        with open(out_file, "w", encoding="utf-8-sig") as f:
            json.dump(rec, f, indent=4, ensure_ascii=False)
        print(f"[{i}] {p['id']} done ({rec['time_taken']:.1f}s)")


if __name__ == "__main__":
    main()
