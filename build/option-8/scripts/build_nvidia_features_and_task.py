from router8.nvidia_features import nvidia_features, nvidia_task_type
from router8.data import load_rows
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_PATH = ROOT / "data" / "nvidia_features_and_task.jsonl"

def main():
    rows = load_rows()
    with open( OUT_PATH, "w", encoding="utf-8" ) as file:
        count = 0
        for row in rows:
            new_row = {}
            new_row["id"] = row["id"]
            new_row["split"] = row["split"]
            new_row["tier"] = row["tier"]
            new_row["message"] = row["message"]
            new_row["task_types"] = nvidia_task_type(row["message"])
            new_row["features"] = nvidia_features(row["message"])
            file.write(json.dumps(new_row)+"\n")
            count += 1
            if count % 100 == 0:
                print(f"{count}/{len(rows)} done")
        

if __name__ == "__main__":
    main()