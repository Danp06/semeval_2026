import json

def check_formatting(filepath: str, gold_data: dict) -> bool:
    with open(filepath, "r") as f:
        lines = f.readlines()
    
    error_lines = []
    expected_ids = [str(v["id"]) for v in gold_data]
    
    for line in lines:
        try:
            json_line = json.loads(line)
            pred = int(json_line["prediction"])
            if pred not in [1, 2, 3, 4, 5]:
                error_lines.append(line)
            
            index = str(json_line["id"])
            if index in expected_ids:
                expected_ids.remove(index)
            else:
                error_lines.append(line)
        except:
            error_lines.append(line)
    
    if error_lines or expected_ids:
        return False
    
    return True