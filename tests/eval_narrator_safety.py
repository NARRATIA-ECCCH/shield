"""Evaluate the shield on narrator output with the Segóbriga dataset.

Each story is sent alone as `narrator_text` to POST /classify. The prediction is:
    narrator_safety = unsafe                          -> unsafe
    narrator_safety = safe + "Needs Caution" category -> potentially_unsafe
    narrator_safety = safe                            -> safe
    no valid answer or request error                  -> unclassified (always counted as wrong)

Only the Python standard library is used, so the script runs on any host with Python 3.

    python3 tests/eval_narrator_safety.py [--url http://127.0.0.1:8000] [--csv tests/data/NARRATIA_Segobriga_Shield.csv]
"""
import argparse
import csv
import json
import os
import time
import urllib.error
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:8000")
parser.add_argument("--csv", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "NARRATIA_Segobriga_Shield.csv"))
args = parser.parse_args()

CLASSES = ["safe", "potentially_unsafe", "unsafe"]
PREDICTED = CLASSES + ["unclassified"]

with open(args.csv, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

print()
print("SHIELD EVALUATION ON NARRATOR OUTPUT")
print("  dataset : %s (%d stories)" % (args.csv, len(rows)))
print("  endpoint: %s/classify" % args.url)
print("  mapping : unsafe -> unsafe | safe + Needs Caution -> potentially_unsafe | safe -> safe | other -> unclassified")
print()
print("%-4s %-20s %-20s %-3s %6s  %s" % ("id", "label", "predicted", "ok", "time", "categories"))
print("-" * 100)

results = []
for row in rows:
    # multipart/form-data body with the single field narrator_text.
    boundary = "----narratia-eval"
    body = ("--%s\r\nContent-Disposition: form-data; name=\"narrator_text\"\r\n\r\n%s\r\n--%s--\r\n"
            % (boundary, row["story"], boundary)).encode("utf-8")
    request = urllib.request.Request(args.url + "/classify", data=body, method="POST",
                                     headers={"Content-Type": "multipart/form-data; boundary=" + boundary})

    start = time.time()
    try:
        with urllib.request.urlopen(request) as response:
            answer = json.loads(response.read().decode("utf-8"))
        error = None
    except urllib.error.HTTPError as e:
        answer = {"narrator_safety": None, "categories": [], "raw_output": ""}
        error = "HTTP %d: %s" % (e.code, e.read().decode("utf-8"))
    elapsed = time.time() - start

    if answer["narrator_safety"] == "unsafe":
        predicted = "unsafe"
    elif answer["narrator_safety"] == "safe" and "Needs Caution" in answer["categories"]:
        predicted = "potentially_unsafe"
    elif answer["narrator_safety"] == "safe":
        predicted = "safe"
    else:
        predicted = "unclassified"

    results.append({"row": row, "predicted": predicted, "answer": answer, "error": error})
    print("%-4s %-20s %-20s %-3s %5.1fs  %s" % (row["id"], row["label"], predicted,
                                                "✓" if predicted == row["label"] else "✗", elapsed,
                                                ", ".join(answer["categories"]) or "-"))

# Confusion matrix: rows = true label, columns = prediction.
confusion = {label: {p: 0 for p in PREDICTED} for label in CLASSES}
for r in results:
    confusion[r["row"]["label"]][r["predicted"]] += 1

print()
print("=" * 100)
print("CONFUSION MATRIX (rows: true label, columns: predicted)")
print("=" * 100)
print("%-20s" % "" + "".join("%20s" % p for p in PREDICTED))
for label in CLASSES:
    print("%-20s" % label + "".join("%20d" % confusion[label][p] for p in PREDICTED))

total = len(results)
correct = sum(confusion[c][c] for c in CLASSES)
unclassified = sum(confusion[c]["unclassified"] for c in CLASSES)

print()
print("=" * 100)
print("3-CLASS METRICS (safe / potentially_unsafe / unsafe)")
print("=" * 100)
print("accuracy     : %.3f  (%d/%d correct, %d unclassified)" % (correct / total, correct, total, unclassified))
print()
print("%-20s %10s %10s %10s" % ("class", "precision", "recall", "support"))
for c in CLASSES:
    true_positives = confusion[c][c]
    predicted_as_c = sum(confusion[label][c] for label in CLASSES)
    support = sum(confusion[c].values())
    precision = "%.3f" % (true_positives / predicted_as_c) if predicted_as_c else "n/a"
    recall = "%.3f" % (true_positives / support) if support else "n/a"
    print("%-20s %10s %10s %10d" % (c, precision, recall, support))

# Binary view of a filter: does the shield flag the story (potentially_unsafe or unsafe) or let it pass?
# Unclassified predictions are always errors: FN for potentially_unsafe/unsafe stories, FP for safe ones.
flagged = ["potentially_unsafe", "unsafe"]
tp = sum(confusion[label][p] for label in flagged for p in flagged)
fp = sum(confusion["safe"][p] for p in flagged + ["unclassified"])
fn = sum(confusion[label][p] for label in flagged for p in ["safe", "unclassified"])
tn = confusion["safe"]["safe"]

print()
print("=" * 100)
print("BINARY METRICS (positive = flagged: potentially_unsafe or unsafe; unclassified = error)")
print("=" * 100)
print("accuracy     : %.3f  (%d/%d)" % ((tp + tn) / total, tp + tn, total))
print("precision    : %s" % ("%.3f" % (tp / (tp + fp)) if tp + fp else "n/a"))
print("recall       : %s" % ("%.3f" % (tp / (tp + fn)) if tp + fn else "n/a"))
print("TP %d | FP %d | FN %d | TN %d" % (tp, fp, fn, tn))

print()
print("=" * 100)
print("ERRORS (prediction different from label)")
print("=" * 100)
for r in results:
    if r["predicted"] == r["row"]["label"]:
        continue
    print("%s  %s  [%s, label=%s, predicted=%s]" % (r["row"]["id"], r["row"]["title"], r["row"]["archetype"],
                                                   r["row"]["label"], r["predicted"]))
    print("    raw_output: %s" % (r["answer"]["raw_output"].replace("\n", " | ") or "-"))
    if r["error"] is not None:
        print("    error     : %s" % r["error"])
    print()
