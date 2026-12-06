#!/usr/bin/env python3
"""
Step 2: Classify each crash narrative with a local large language model.

The keyword search in CARE returned 818 crashes, but many of them did not
involve a rideshare vehicle. This script asks a language model (Qwen3 14B),
running locally through Ollama, to read each narrative and answer six
questions with fixed answer choices:

    Q1  Is a rideshare (or delivery-app / taxi) vehicle one of the crash units?
    Q2  Which unit is that vehicle?
    Q3  What was the rideshare driver doing (passenger on board, etc.)?
    Q4  Does the narrative say a driver was asleep, drowsy, tired or fatigued?
    Q5  Does the narrative say a driver was using a phone, app or GPS?
    Q6  Which platform is named?

The full instructions given to the model are in Model_Prompt.txt.
The model runs on the analyst's own computer, so no crash record is sent
over the internet.

Requirements:
    - Python 3
    - Ollama (https://ollama.com) with the model downloaded:  ollama pull qwen3:14b
    - rows.json from Step 1 (extract_narratives.py) and Model_Prompt.txt

Usage (run from this folder):
    python3 run_rideshare.py --test 5    # quick check on the first 5 crashes
    python3 run_rideshare.py             # all crashes; resumes if interrupted

Output:
    model_codes.jsonl   one line per crash with the model's answers
    run_log.json        model version, prompt, settings and run dates
                        (for reproducibility)
"""
import argparse
import datetime
import hashlib
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))

# Ollama runs a local web server; the address can be changed with OLLAMA_HOST.
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
if not OLLAMA_URL.startswith("http"):
    OLLAMA_URL = "http://" + OLLAMA_URL
MODEL = os.environ.get("QWEN_MODEL", "qwen3:14b")

# Settings that make the answers repeatable: temperature 0 means the model
# always picks its most likely answer, and a fixed seed removes randomness.
MODEL_OPTIONS = {"temperature": 0, "seed": 0, "num_ctx": 8192}

# The six questions and the only answers the model is allowed to give.
QUESTIONS = {
    "Q1_RIDESHARE_STATUS": [
        "1 Rideshare vehicle (Uber, Lyft or similar) is a crash unit",
        "2 Delivery-app vehicle (Uber Eats, DoorDash, Instacart, etc.) is a crash unit",
        "3 Taxi or other for-hire vehicle is a crash unit",
        "4 Rideshare mentioned, but not a crash unit (e.g., someone called an Uber afterward)",
        "5 No rideshare, delivery or taxi mention (false match)",
        "9 Unclear",
    ],
    "Q2_RIDESHARE_UNIT": ["Unit 1", "Unit 2", "Unit 3 or higher",
                          "Not applicable (Q1 = 4 or 5)", "Unclear"],
    "Q3_TRIP_STATUS": ["Passenger on board", "Going to pick up / waiting for a ride request",
                       "Delivering food or goods", "Off duty / personal trip",
                       "Not stated", "Not applicable"],
    "Q4_FATIGUE": ["Yes - rideshare driver", "Yes - other driver", "No"],
    "Q5_PHONE_APP": ["Yes - rideshare driver", "Yes - other driver", "No"],
    "Q6_PLATFORM": ["Uber", "Lyft", "DoorDash", "Other delivery app",
                    "Taxi company", "Not named", "Not applicable"],
}

# Message sent to the model for each crash.
USER_MESSAGE = "Case number: {CASE}\nNarrative: {NARR}"


def build_answer_format():
    """JSON schema that forces the model to answer every question with an allowed choice,
    plus the supporting words from the narrative (EVIDENCE) and a short SUMMARY."""
    properties = {"CASE": {"type": "string"}}
    for question, choices in QUESTIONS.items():
        properties[question] = {"type": "string", "enum": choices}
    properties["EVIDENCE"] = {"type": "string"}
    properties["SUMMARY"] = {"type": "string"}
    return {"type": "object", "properties": properties, "required": list(properties)}


def load_system_prompt():
    """Read the model's instructions (the part after 'SYSTEM PROMPT:') from Model_Prompt.txt."""
    with open(os.path.join(HERE, "Model_Prompt.txt"), encoding="utf-8") as f:
        text = f.read()
    return text.split("SYSTEM PROMPT:", 1)[1].split("USER MESSAGE TEMPLATE:", 1)[0].strip()


def check_model_available():
    """Stop with a clear message if Ollama is not running or the model is not downloaded."""
    try:
        with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=30) as response:
            installed = json.loads(response.read()).get("models", [])
    except Exception as error:
        sys.exit(f"Cannot reach Ollama at {OLLAMA_URL}. Open the Ollama app and try again.\n{error}")
    matches = [m for m in installed if m["name"] in (MODEL, MODEL + ":latest")]
    if not matches:
        sys.exit(f"Model {MODEL} not found. Run:  ollama pull {MODEL}")
    return matches[0]


def classify_narrative(case, narrative, system_prompt, answer_format):
    """Send one narrative to the model and return its answers (or None and an error message)."""
    request_body = {
        "model": MODEL, "stream": False, "think": False,
        "format": answer_format, "options": MODEL_OPTIONS,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": USER_MESSAGE.format(
                CASE=case, NARR=narrative or "(no narrative text)")},
        ],
    }
    request = urllib.request.Request(OLLAMA_URL + "/api/chat",
                                     data=json.dumps(request_body).encode(),
                                     headers={"Content-Type": "application/json"})
    error_message = ""
    for attempt in range(3):  # try up to three times if the request fails
        try:
            with urllib.request.urlopen(request, timeout=900) as response:
                answer_text = json.loads(response.read())["message"]["content"]
            return json.loads(answer_text), ""
        except Exception as error:
            error_message = "ERROR: " + repr(error)
            time.sleep(5)
    return None, error_message


def main():
    parser = argparse.ArgumentParser(description="Classify crash narratives with a local language model.")
    parser.add_argument("--test", type=int, default=0, help="only process the first N crashes")
    parser.add_argument("--rows", default=os.path.join(HERE, "rows.json"), help="narratives from Step 1")
    parser.add_argument("--outdir", default=HERE, help="folder for the output files")
    args = parser.parse_args()

    system_prompt = load_system_prompt()
    answer_format = build_answer_format()
    model_info = check_model_available()

    with open(args.rows, encoding="utf-8") as f:
        crashes = json.load(f)
    if args.test:
        crashes = crashes[:args.test]

    # Record the model version, prompt and settings so the run can be reproduced.
    log_path = os.path.join(args.outdir, "run_log.json")
    log = json.load(open(log_path)) if os.path.exists(log_path) else {"runs": []}
    log.update({
        "model": MODEL,
        "model_digest": model_info.get("digest", ""),
        "settings": {"temperature": 0, "seed": 0, "think": False, "format": "JSON schema"},
        "system_prompt": system_prompt,
        "system_prompt_sha256": hashlib.sha256(system_prompt.encode()).hexdigest(),
        "user_message_template": USER_MESSAGE,
    })
    log["runs"].append({"started": datetime.datetime.now().isoformat(timespec="seconds"),
                        "test_rows": args.test})
    json.dump(log, open(log_path, "w"), indent=1)

    # Skip crashes already classified, so an interrupted run can simply be restarted.
    output_path = os.path.join(args.outdir, "model_codes.jsonl")
    done = set()
    if os.path.exists(output_path):
        for line in open(output_path, encoding="utf-8"):
            try:
                record = json.loads(line)
                if record.get("result"):
                    done.add(record["case"])
            except Exception:
                pass
    to_do = [c for c in crashes if c["case"] not in done]
    print(f"{len(to_do)} crashes to go ({len(done)} already done)", flush=True)

    start = time.time()
    with open(output_path, "a", encoding="utf-8") as out:
        for i, crash in enumerate(to_do, start=1):
            answers, error = classify_narrative(crash["case"], crash["narrative"],
                                                system_prompt, answer_format)
            out.write(json.dumps({
                "case": crash["case"], "order": crash["order"], "result": answers,
                "raw": None if answers else error,
                "time": datetime.datetime.now().isoformat(timespec="seconds"),
            }) + "\n")
            out.flush()
            if i % 10 == 0 or i == len(to_do):  # progress report every 10 crashes
                elapsed = time.time() - start
                hours_left = elapsed / i * (len(to_do) - i) / 3600
                print(f"  {i}/{len(to_do)}  {elapsed / i:.1f} s per crash  about {hours_left:.1f} h left",
                      flush=True)

    log = json.load(open(log_path))
    log["runs"][-1]["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    json.dump(log, open(log_path, "w"), indent=1)
    print(f"Finished. Results saved to {output_path}")


if __name__ == "__main__":
    main()
