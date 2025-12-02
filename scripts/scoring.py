from format_check import check_formatting
from scipy.stats import spearmanr
import statistics
import json
import os
import sys

def get_standard_deviation(l):
    return statistics.stdev(l) if len(l) > 1 else 0

def get_average(l):
    return sum(l)/len(l)

def get_gold_by_id(id, gold_data):
    for line in gold_data:
        if str(line["id"]) == str(id):
            return line

def is_within_standard_deviation(prediction, labels):
    avg = get_average(labels)
    stdev = get_standard_deviation(labels)
    if (avg - stdev) < prediction < (avg + stdev):
        return True
    if abs(avg - prediction) < 1:
        return True
    return False

def spearman_evaluation_score(predictions_filepath: str, gold_data: dict):
    gold_list = ["-"] * len(gold_data)
    pred_list = ["-"] * len(gold_data)
    
    with open(predictions_filepath, "r") as f:
        pred_lines = f.readlines()
    
    for line in pred_lines:
        line = json.loads(line)
        gold_list[int(line["id"])] = get_average(
            get_gold_by_id(line["id"], gold_data)["label"])
        pred_list[int(line["id"])] = line["prediction"]
    
    corr, value = spearmanr(pred_list, gold_list)
    return corr, value

def accuracy_within_standard_deviation_score(predictions_filepath, gold_data):
    with open(predictions_filepath, "r") as f:
        pred_lines = f.readlines()
    
    correct_guesses = 0
    wrong_guesses = 0
    
    for line in pred_lines:
        line = json.loads(line)
        labels = get_gold_by_id(line["id"], gold_data)["label"]
        if is_within_standard_deviation(line["prediction"], labels):
            correct_guesses += 1
        else:
            wrong_guesses += 1
    
    return correct_guesses / (correct_guesses + wrong_guesses)

def evaluate(ref_file, pred_file):
    with open(ref_file, "r") as f:
        gold_data = [json.loads(line) for line in f.readlines()]
    
    if not check_formatting(pred_file, gold_data):
        return None
    
    corr, p_value = spearman_evaluation_score(pred_file, gold_data)
    acc = accuracy_within_standard_deviation_score(pred_file, gold_data)
    
    return {"spearman": corr, "spearman_pvalue": p_value, "accuracy": acc}