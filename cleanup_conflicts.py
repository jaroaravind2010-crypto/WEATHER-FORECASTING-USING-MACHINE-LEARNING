import os

def clean_csv():
    # Keep the HEAD version of the CSV
    with open("delhi_weather_datasets.csv", "r", encoding="utf-8") as f:
        lines = f.readlines()
    
    # Markers discovered:
    # 1: <<<<<<< HEAD
    # 100993: =======
    # 201985: >>>>>>> ...
    
    # Line 1 is index 0.
    # We want line 2 (index 1) to line 100992 (index 100991).
    cleaned = lines[1:100992]
    
    with open("delhi_weather_datasets.csv", "w", encoding="utf-8", newline="") as f:
        f.writelines(cleaned)
    print(f"CSV cleaned. Retained {len(cleaned)} rows.")

def clean_python_file(filename):
    with open(filename, "r", encoding="utf-8") as f:
        lines = f.readlines()
    
    new_lines = []
    in_conflict = False
    keep_this_part = True
    
    for line in lines:
        if line.startswith("<<<<<<<"):
            in_conflict = True
            keep_this_part = True # Keep HEAD part
        elif line.startswith("======="):
            keep_this_part = False # Skip incoming part
        elif line.startswith(">>>>>>>"):
            in_conflict = False
            keep_this_part = True
        else:
            if keep_this_part:
                new_lines.append(line)
    
    with open(filename, "w", encoding="utf-8", newline="") as f:
        f.writelines(new_lines)
    print(f"{filename} cleaned.")

if __name__ == "__main__":
    clean_csv()
    clean_python_file("train_lstm.py")
